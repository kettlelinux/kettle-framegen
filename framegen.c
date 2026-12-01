// SPDX-License-Identifier: BSD-3-Clause
// VK_LAYER_KETTLE_framegen: frame generation for Vulkan games (Proton's DXVK and vkd3d-proton
// included), Kettle Linux's own.
//
// Everything runs on the game's own VkDevice and present queue: no second device and no
// images shared between devices. On each vkQueuePresentKHR the layer
//   1. copies the presented image into its history (two frames, ping-pong),
//   2. builds that frame's luma pyramid,
//   3. estimates motion between the previous and this frame, coarse to fine (motion.comp),
//   4. acquires spare swapchain images and fills them with frames interpolated along that
//      motion (synth.comp),
//   5. presents them, then the game's frame. FIFO paces the lot.
// Swapchains get MAX_GEN extra images for the generated frames and TRANSFER_SRC/DST usage.
//
// Loaded only with KETTLE_FG=1 (set per game by the Frame Generation plugin). Settings come
// from a per-game file, reread while the game runs, and KETTLE_FG_* variables; see config_load.
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <ctype.h>
#include <dlfcn.h>
#include <time.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>

#include "shaders.h"

#define EXPORT __attribute__((visibility("default")))
#define LAYER "VK_LAYER_KETTLE_framegen"
#define KEY(h) (*(void **)(h))
#define MAX_GEN 2
#define MAX_BURST 16          // generated frames per rendered one (3x); beyond it, too few real frames
#define RING 3             // presents in flight
#define REC_CHUNK (64u << 20)  // bytes per buffer of a recording (see rec_start())
#define MAX_QUEUES 64
// GPU timestamps per present: start, then the end of each stage
enum { TS_START, TS_PYRAMID, TS_MOTION, TS_SYNTH, TS_OUTPUT, NTS };
#define ACQUIRE_TIMEOUT 100000000ull  // ns
#define PROBE_TIMEOUT 50000000ull     // ns: a few refreshes, as long as FIFO takes to free an image
#define PROBE_WAIT 2.0                // s: after a timeout, the first try for one more spare image...
#define PROBE_WAIT_MAX 60.0           // ...doubling while it finds none, up to this
#define LATENCY_TIMEOUT 100000000ull  // ns: "latency = low" waits no longer for a frame to be shown
#define PACE_TRY 10.0       // s: multiplier = auto tries one less this long after a change, and
                            // doesn't raise past a raise that showed no more frames for this long...
#define PACE_TRY_MAX 300.0  // ...doubling after each failure, up to this

static void say(const char *fmt, ...)
{
    va_list ap;
    va_start(ap, fmt);
    fputs(LAYER ": ", stderr);
    vfprintf(stderr, fmt, ap);
    fputc('\n', stderr);
    va_end(ap);
}

static double now_s(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

// ---------- settings ----------

struct config {
    int multiplier;        // frames shown per rendered one; 1 = off, 0 = auto (see pace())
    float refresh;         // display refresh rate in Hz for auto; 0 = measure it
    float min_fps;         // below this rendered rate, no generated frames; 0 = no floor (see below_min_fps())
    float flow_scale;      // motion estimation resolution, fraction of the frame
    bool flow;             // false: plain blend without motion ("mode = blend")
    bool fifo;             // force FIFO presentation (read at swapchain creation)
    bool preserve_images;  // no extra swapchain images (read at swapchain creation)
    int space;             // -1 auto, 0 off, 1 on: the layer spaces its presents a refresh apart (see space_wait())
    bool smooth;           // spaced presents wait for the GPU and keep to a refresh grid (see present_frames())
    bool stats;            // log GPU time every 2 s
    bool low_latency;      // "latency = low": hold the game until its previous frame is shown
    char dump[512];        // save the next generated frames here ("dump = <dir>", see dump())
    int burst;             // "burst = <n>": instead, the next n real frames in a row (see burst())
    float record;          // "record = <s>": instead, every frame shown for this long (see rec_start())
    VkRect2D record_crop;  // "record_crop = WxH+X+Y": ...only this part of them; width 0: all
    unsigned dump_serial;  // counts file loads that asked for a dump
};

static pthread_mutex_t cfg_lock = PTHREAD_MUTEX_INITIALIZER;
static struct config cfg;
static unsigned cfg_dump_serial;
static bool cfg_loaded;
static char cfg_path[1024];
static struct timespec cfg_mtime;
static double cfg_checked;

static bool parse_bool(const char *v)
{
    return !strcmp(v, "1") || !strcasecmp(v, "true") || !strcasecmp(v, "on") || !strcasecmp(v, "yes");
}

static void config_set(struct config *c, const char *k, const char *v)
{
    if (!strcmp(k, "multiplier"))
        c->multiplier = !strcasecmp(v, "auto") ? 0 : atoi(v) < 1 ? 1 : atoi(v);
    else if (!strcmp(k, "refresh"))
        c->refresh = strtof(v, NULL);
    else if (!strcmp(k, "min_fps"))
        c->min_fps = strtof(v, NULL);
    else if (!strcmp(k, "flow_scale"))
        c->flow_scale = strtof(v, NULL);
    else if (!strcmp(k, "mode"))
        c->flow = strcmp(v, "blend") != 0;
    else if (!strcmp(k, "fifo"))
        c->fifo = parse_bool(v);
    else if (!strcmp(k, "preserve_images"))
        c->preserve_images = parse_bool(v);
    else if (!strcmp(k, "space"))
        c->space = !strcasecmp(v, "auto") ? -1 : parse_bool(v) ? 1 : 0;
    else if (!strcmp(k, "smooth"))
        c->smooth = parse_bool(v);
    else if (!strcmp(k, "latency"))
        c->low_latency = !strcasecmp(v, "low");
    else if (!strcmp(k, "stats"))
        c->stats = parse_bool(v);
    else if (!strcmp(k, "burst"))
        c->burst = atoi(v);
    else if (!strcmp(k, "dump"))
        snprintf(c->dump, sizeof(c->dump), "%s", v);
    else if (!strcmp(k, "record"))
        c->record = strtof(v, NULL);
    else if (!strcmp(k, "record_crop")) {
        unsigned w, h;
        int x = 0, y = 0;
        if (sscanf(v, "%ux%u+%d+%d", &w, &h, &x, &y) >= 2)
            c->record_crop = (VkRect2D){ { x, y }, { w, h } };
    }
}

static char *trim(char *s)
{
    while (isspace((unsigned char)*s) || *s == '"')
        s++;
    char *e = s + strlen(s);
    while (e > s && (isspace((unsigned char)e[-1]) || e[-1] == '"'))
        *--e = 0;
    return s;
}

// Defaults, then the per-game file (`key = value` lines), then KETTLE_FG_<KEY> variables.
static void config_load(void)
{
    struct config c = { .multiplier = 2, .flow_scale = 0.5f, .flow = true, .fifo = true, .space = -1 };
    FILE *f = fopen(cfg_path, "r");
    if (f) {
        char line[1024];  // a dump path takes up to 511
        while (fgets(line, sizeof(line), f)) {
            if (!strchr(line, '\n') && !feof(f)) {  // longer still: dropped whole, not read in pieces
                int ch;
                while ((ch = fgetc(f)) != '\n' && ch != EOF)
                    ;
                continue;
            }
            // `#` starts a comment at the start of a line or after whitespace (a dump path
            // may contain one)
            for (char *h = line; (h = strchr(h, '#')); h++)
                if (h == line || isspace((unsigned char)h[-1])) {
                    *h = 0;
                    break;
                }
            char *eq = strchr(line, '=');
            if (!eq)
                continue;
            *eq = 0;
            config_set(&c, trim(line), trim(eq + 1));
        }
        fclose(f);
    }
    static const char *const keys[] = { "multiplier", "refresh", "min_fps", "flow_scale", "mode", "fifo", "preserve_images", "space", "smooth", "stats", "latency" };
    for (size_t i = 0; i < sizeof(keys) / sizeof(*keys); i++) {
        char env[64];
        snprintf(env, sizeof(env), "KETTLE_FG_%s", keys[i]);
        for (char *p = env; *p; p++)
            *p = toupper((unsigned char)*p);
        const char *v = getenv(env);
        if (v && *v)
            config_set(&c, keys[i], v);
    }
    if (c.multiplier > MAX_GEN + 1)
        c.multiplier = MAX_GEN + 1;
    if (!(c.flow_scale >= 0.1f))  // NaN too
        c.flow_scale = 0.1f;
    if (c.flow_scale > 1.0f)
        c.flow_scale = 1.0f;
    if (!(c.refresh > 0.0f) || isinf(c.refresh))  // NaN too
        c.refresh = 0.0f;
    if (!(c.record > 0.0f))
        c.record = 0.0f;
    if (c.record > 600.0f)  // inf too; a frame count the size of a uint32_t is far beyond the heap
        c.record = 600.0f;
    if (!(c.min_fps > 0.0f) || isinf(c.min_fps))
        c.min_fps = 0.0f;
    if (c.dump[0])
        cfg_dump_serial++;
    c.dump_serial = cfg_dump_serial;
    cfg = c;
}

// ---------- status ----------

// The multiplier in use, for tools that show it (with multiplier = auto it isn't in the settings):
// $XDG_RUNTIME_DIR/kettle-framegen/<pid>, "multiplier=<n>", rewritten when it changes.
static char status_path[4096];
static int status_mult = -1;

static void status_write(int mult)
{
    if (__atomic_exchange_n(&status_mult, mult, __ATOMIC_RELAXED) == mult)
        return;
    static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&lock);
    const char *rt = getenv("XDG_RUNTIME_DIR");
    if (rt && *rt) {
        char tmp[sizeof(status_path) + 8];
        snprintf(status_path, sizeof(status_path), "%s/kettle-framegen", rt);
        mkdir(status_path, 0700);
        snprintf(status_path, sizeof(status_path), "%s/kettle-framegen/%d", rt, (int)getpid());
        snprintf(tmp, sizeof(tmp), "%s.tmp", status_path);
        FILE *f = fopen(tmp, "w");
        if (f) {
            fprintf(f, "multiplier=%d\n", __atomic_load_n(&status_mult, __ATOMIC_RELAXED));
            if (fclose(f) || rename(tmp, status_path))
                unlink(tmp);
        }
    }
    pthread_mutex_unlock(&lock);
}

__attribute__((destructor)) static void status_remove(void)
{
    if (status_path[0])
        unlink(status_path);
}

// Current settings; checks the file for changes at most twice a second.
static struct config config_get(void)
{
    pthread_mutex_lock(&cfg_lock);
    double t = now_s();
    bool changed = false;
    if (!cfg_loaded) {
        const char *p = getenv("KETTLE_FG_CONFIG"), *app = getenv("SteamAppId");
        const char *xdg = getenv("XDG_CONFIG_HOME"), *home = getenv("HOME");
        if (!app || !*app || !strcmp(app, "0"))
            app = "default";
        if (p && *p)
            snprintf(cfg_path, sizeof(cfg_path), "%s", p);
        else if (xdg && *xdg)
            snprintf(cfg_path, sizeof(cfg_path), "%s/kettle-framegen/%s.conf", xdg, app);
        else
            snprintf(cfg_path, sizeof(cfg_path), "%s/.config/kettle-framegen/%s.conf", home ? home : "", app);
        cfg_loaded = changed = true;
    } else if (t - cfg_checked >= 0.5) {
        struct stat st;
        struct timespec m = { 0 };
        if (!stat(cfg_path, &st))
            m = st.st_mtim;
        changed = m.tv_sec != cfg_mtime.tv_sec || m.tv_nsec != cfg_mtime.tv_nsec;
    }
    if (changed) {
        struct stat st;
        cfg_mtime = (struct timespec){ 0 };
        if (!stat(cfg_path, &st))
            cfg_mtime = st.st_mtim;
        config_load();
        char mult[8] = "auto";
        if (cfg.multiplier)
            snprintf(mult, sizeof(mult), "%dx", cfg.multiplier);
        char min[32] = "";
        if (cfg.min_fps > 0)
            snprintf(min, sizeof(min), ", min %.0f fps", cfg.min_fps);
        say("%s: %s%s, %s, flow scale %.2f%s%s", cfg_path, mult, min, cfg.flow ? "motion" : "blend",
            cfg.flow_scale, cfg.fifo ? ", fifo" : "", cfg.preserve_images ? ", preserve images" : "");
    }
    if (changed || t - cfg_checked >= 0.5)
        cfg_checked = t;
    struct config c = cfg;
    pthread_mutex_unlock(&cfg_lock);
    return c;
}

// ---------- dispatch bookkeeping ----------

struct inst {
    struct inst *next;
    void *key;
    VkInstance handle;
    PFN_vkGetInstanceProcAddr gipa;
    PFN_vkDestroyInstance DestroyInstance;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties GetPhysicalDeviceQueueFamilyProperties;
    PFN_vkGetPhysicalDeviceMemoryProperties GetPhysicalDeviceMemoryProperties;
    PFN_vkGetPhysicalDeviceProperties GetPhysicalDeviceProperties;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR GetPhysicalDeviceSurfaceCapabilitiesKHR;
    PFN_vkGetPhysicalDeviceSurfaceCapabilities2KHR GetPhysicalDeviceSurfaceCapabilities2KHR;  // where surface_caps2
    PFN_vkEnumerateDeviceExtensionProperties EnumerateDeviceExtensionProperties;
    PFN_vkGetPhysicalDeviceFeatures2 GetPhysicalDeviceFeatures2;
    bool surface_caps2;  // VK_KHR_get_surface_capabilities2 is on (VK_EXT_present_timing needs it)
};

#define DEV_FUNCS(X)                                                                           \
    X(DestroyDevice) X(GetDeviceQueue) X(GetDeviceQueue2) X(QueueSubmit)                       \
    X(CreateSwapchainKHR) X(DestroySwapchainKHR) X(GetSwapchainImagesKHR)                      \
    X(AcquireNextImageKHR) X(AcquireNextImage2KHR) X(QueuePresentKHR)                          \
    X(CreateImage) X(DestroyImage) X(GetImageMemoryRequirements) X(AllocateMemory)            \
    X(FreeMemory) X(BindImageMemory) X(CreateImageView) X(DestroyImageView)                    \
    X(CreateSampler) X(DestroySampler) X(CreateShaderModule) X(DestroyShaderModule)            \
    X(CreateDescriptorSetLayout) X(DestroyDescriptorSetLayout) X(CreatePipelineLayout)         \
    X(DestroyPipelineLayout) X(CreateComputePipelines) X(DestroyPipeline)                      \
    X(CreateDescriptorPool) X(DestroyDescriptorPool) X(AllocateDescriptorSets)                 \
    X(UpdateDescriptorSets) X(CreateCommandPool) X(DestroyCommandPool)                         \
    X(AllocateCommandBuffers) X(BeginCommandBuffer) X(EndCommandBuffer)                        \
    X(CreateFence) X(DestroyFence) X(WaitForFences) X(ResetFences)                             \
    X(CreateSemaphore) X(DestroySemaphore)                                                     \
    X(CreateQueryPool) X(DestroyQueryPool) X(GetQueryPoolResults)                              \
    X(CmdPipelineBarrier) X(CmdCopyImage) X(CmdBindPipeline) X(CmdBindDescriptorSets)         \
    X(CmdPushConstants) X(CmdDispatch) X(CmdResetQueryPool) X(CmdWriteTimestamp)            \
    X(CreateBuffer) X(DestroyBuffer) X(GetBufferMemoryRequirements) X(BindBufferMemory)       \
    X(MapMemory) X(CmdCopyImageToBuffer) X(FreeCommandBuffers) X(CmdFillBuffer) X(CmdCopyBuffer) \
    X(GetFenceStatus) X(InvalidateMappedMemoryRanges)

struct dev {
    struct dev *next;
    void *key;
    VkDevice handle;
    VkPhysicalDevice phys;
    struct inst *inst;
    PFN_vkGetDeviceProcAddr gdpa;
    PFN_vkSetDeviceLoaderData set_loader_data;
#define X(n) PFN_vk##n n;
    DEV_FUNCS(X)
#undef X
    VkPhysicalDeviceMemoryProperties mem;
    VkQueueFamilyProperties *families;
    uint32_t nfamilies;
    float ts_period;
    VkDeviceSize atom;  // nonCoherentAtomSize
    uint32_t wide_x;    // shaders.h: wide_group_x()
    struct { VkQueue queue; uint32_t family; } queues[MAX_QUEUES];
    uint32_t nqueues;
    // shared by all swapchains, created with the first one that needs them
    bool pipes_ready;
    VkSampler sampler;
    VkDescriptorSetLayout dsl[NPIPE];
    VkPipelineLayout layout[NPIPE];
    VkPipeline pipe[NPIPE];
    // VK_KHR_present_wait (and the present_id it needs), for "latency = low" and its stats
    PFN_vkWaitForPresentKHR WaitForPresentKHR;
    bool game_ids;  // the game enabled present ids itself: its own then, never mixed with the layer's
#ifdef VK_KHR_present_wait2
    // the game's VK_KHR_present_wait2: its ids then come in VkPresentId2KHR (DXVK 2.7 on Turnip)
    PFN_vkWaitForPresent2KHR WaitForPresent2KHR;
#endif
#ifdef VK_EXT_present_timing
    PFN_vkGetSwapchainTimingPropertiesEXT GetSwapchainTimingPropertiesEXT;  // the refresh rate
#endif
};

struct img {
    VkImage image;
    VkDeviceMemory mem;
    VkImageView view;
};

// multiplier = auto, per swapchain (see pace())
struct pacing {
    int n;                  // frames shown per rendered one; 0 until the first present
    uint64_t waited_ns;     // display waits this window (atomic: the game may acquire on another thread)
    double win_t;           // window start
    uint32_t win_n, win_shown;  // presents and frames shown in it
    bool settle;            // n just changed: the window mixes both, skip it
    double hz_shown, hz_t;  // decayed sums over windows FIFO held back; their ratio is the refresh rate
    double down_at, down_wait;  // next try at n - 1, and the wait after that
    bool trying;            // n - 1 is being tried
    double up_fps;          // after a raise: rendered fps before it, else 0
    int up_from, cap;       // ...and the multiplier before it; the highest allowed until cap_until
    int up_short;           // windows since the raise that fell short
    double cap_until, cap_wait;  // ...and how long the next failed raise caps it
};

// A recording (rec_start()): the frames shown, in the order they are shown, copied on the GPU into
// buffers made for all of them beforehand and written out by a thread of its own
struct rec_frame {
    uint64_t present;  // the game's frame it belongs to
    uint8_t gen, ngen;  // generated frame gen of ngen before it, or gen == ngen: the game's own
    double t;          // when it was queued for the display, s since the recording started
};

struct rec {
    char dir[512];
    VkRect2D crop;
    bool ten, bgr;          // pixel format (as hist_format, bgr)
    bool coherent;          // else ready frames are invalidated before the writer reads them
    uint32_t n, per_chunk;  // frames there is room for, frames per buffer
    uint32_t nchunks;
    VkDeviceSize one, chunk_size;  // bytes per frame, per buffer's memory
    VkBuffer *buf;
    VkDeviceMemory *mem;
    uint8_t **px;
    struct rec_frame *frames;
    uint32_t used;          // frames copied (or being copied)
    uint32_t first[RING];   // the first frame each ring slot's commands copy, UINT32_MAX: none
    double t0, until;       // started at, copies frames until
    bool stopped;           // no more frames: rec_stop()
    uint32_t ready;         // atomic: frames whose copies finished; the writer writes up to here
    bool end;               // atomic: ready won't grow beyond used
    bool done;              // atomic: the writer wrote everything
    pthread_t thread;
};

// min_fps, per swapchain (see below_min_fps())
struct rate_floor {
    double win_t;               // window start, 0 before the first present with a floor set
    uint32_t win_n, win_shown;  // presents and frames shown in it
    uint64_t waited_ns;         // display waits in it (atomic, as pacing's)
    int below;                  // windows in a row below the floor
    bool off;                   // generation off for it
};

struct frame {  // one present in flight
    VkCommandBuffer cmd;
    VkFence fence;
    VkSemaphore acquired[MAX_GEN];
    bool pending;
};

struct swapchain {
    struct swapchain *next;
    VkSwapchainKHR handle;
    struct dev *dev;
    VkExtent2D extent;
    VkFormat hist_format;  // swapchain pixels copied raw: RGBA8 or A2B10G10R10
    bool bgr;              // ...holding BGR(A)
    bool fifo;             // forced to FIFO, also where the game picks a mode per present
    bool mode_said;        // logged that the game asked for another mode
    VkImage *images;
    uint32_t nimages;
    // Waited on by the present of each image. Per image, not per frame: a present's semaphore
    // is only free again once its image has been acquired again.
    VkSemaphore *present_sems;
    // Generated frames per present that found a spare image; after a timeout, one more is
    // tried at probe_at, probe_wait after the last try (see present_frames())
    uint32_t gen_limit;
    unsigned dump_serial;  // last config dump request served
    struct {               // burst(): a run of real frames being captured
        uint32_t n, i;
        char dir[512];
        VkBuffer buf;
        VkDeviceMemory mem;
        uint32_t *px;
        VkCommandBuffer cmd[MAX_BURST];
        VkFence fence[MAX_BURST];
    } burst;
    struct rec *rec;       // rec_start(): every frame shown, being recorded
    double probe_at, probe_wait;
    // Created on the first present (they need the present queue's family): the frame ring,
    // and the flow resources, rebuilt when flow_scale changes. broken: creating them failed,
    // frames pass through untouched until another try at retry_at (memory may come free); the
    // wait doubles with each failure, up to 5 minutes.
    bool ring_built, flow_built, broken;
    double retry_at, retry_wait;
    uint32_t family;
    float flow_scale;
    VkCommandPool pool;
    struct frame frames[RING];
    uint64_t count;
    VkQueryPool queries;
    uint32_t levels;
    VkExtent2D luma[MAX_LEVELS], mv[MAX_LEVELS];
    struct img hist[2], pyr[2], mvl[MAX_LEVELS], mvf[2], out[MAX_GEN], still;  // still: synth.comp's HUD mask
    struct img slide[2];  // slide.comp: HUD content sliding sideways, per history slot
    VkImageView pyr_level[2][MAX_LEVELS];
    VkDescriptorPool dpool;
    VkDescriptorSet ds_luma[2], ds_down[2][MAX_LEVELS], ds_motion[2][MAX_LEVELS], ds_filter[2], ds_still[2], ds_slide[2];
    VkDescriptorSet ds_synth[2][MAX_GEN];
    int cur;             // history slot the next presented frame goes to
    bool have_prev;      // the other slot holds the previous frame and its pyramid
    bool still_kept;     // still holds a mask from before (still.comp keeps a history in it)
    bool slide_kept[2];  // slide[s] was written (slide.comp reads the other slot's as its history)
    bool have_mv;        // mvf of the other slot holds the previous frame's vectors
    bool fresh;          // images still in UNDEFINED layout
    double gpu_ms[NTS], stat_t;  // per stage (gpu_ms[0]: total), summed over gpu_n presents
    uint32_t gpu_n, shown;
    VkBuffer cut;                // blocks no vector matched (filter.comp -> synth.comp)
    VkDeviceMemory cut_mem;
    struct pacing pace;
    struct rate_floor floor;
    // Latency (present_wait): the id of the game's last presented frame and of the one before,
    // and per stats period: presents, how many found the one before not yet shown, time waited
    uint64_t present_id, prev_id;
    bool prev_id2;          // prev_id came in VkPresentId2KHR
    uint32_t lat_n, lat_behind;
    double lat_wait;
    bool timing;            // created for VK_EXT_present_timing: the display tells its refresh rate
    bool wait2;             // the game created it for VK_KHR_present_wait2 (see present_game())
    float timing_hz;        // ...which it last told, 0 until it does
    double timing_at;       // when to ask again
    bool space;             // the layer spaces its presents a refresh apart (see space_wait())
    double space_last;      // when its last present was due (the refresh grid it keeps to)
    double space_out;       // when that present's call returned (it can block)
    double space_slept;     // stats: time spent spacing, and the presents it was spread over
    uint32_t space_n;
};

static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
static struct inst *insts;
static struct dev *devs;
static struct swapchain *swapchains;

static void *find_key(void *list, void *key)
{
    // inst and dev both start with {next, key}
    struct node { struct node *next; void *key; };
    pthread_mutex_lock(&lock);
    struct node *n = list;
    while (n && n->key != key)
        n = n->next;
    pthread_mutex_unlock(&lock);
    return n;
}

static void *unlink_key(void **list, void *key)
{
    struct node { struct node *next; void *key; };
    pthread_mutex_lock(&lock);
    struct node **p = (struct node **)list, *n;
    while ((n = *p) && n->key != key)
        p = &n->next;
    if (n)
        *p = n->next;
    pthread_mutex_unlock(&lock);
    return n;
}

#define find_inst(k) ((struct inst *)find_key(insts, (k)))
#define find_dev(k) ((struct dev *)find_key(devs, (k)))

// Non-dispatchable handles are only unique within their device
static struct swapchain *find_sc(struct dev *d, VkSwapchainKHR h, bool unlink)
{
    pthread_mutex_lock(&lock);
    struct swapchain **p = &swapchains, *s;
    while ((s = *p) && (s->handle != h || s->dev != d))
        p = &s->next;
    if (s && unlink)
        *p = s->next;
    pthread_mutex_unlock(&lock);
    return s;
}

static uint32_t queue_family(struct dev *d, VkQueue q)
{
    uint32_t f = UINT32_MAX;
    pthread_mutex_lock(&lock);
    for (uint32_t i = 0; i < d->nqueues; i++)
        if (d->queues[i].queue == q)
            f = d->queues[i].family;
    pthread_mutex_unlock(&lock);
    return f;
}

static void note_queue(struct dev *d, VkQueue q, uint32_t family)
{
    if (!q || queue_family(d, q) != UINT32_MAX)
        return;
    pthread_mutex_lock(&lock);
    if (d->nqueues < MAX_QUEUES) {
        d->queues[d->nqueues].queue = q;
        d->queues[d->nqueues++].family = family;
    }
    pthread_mutex_unlock(&lock);
}

static const void *find_struct(const void *chain, VkStructureType type)
{
    for (const VkBaseInStructure *s = chain; s; s = s->pNext)
        if (s->sType == type)
            return s;
    return NULL;
}

// ---------- GPU resources ----------

static bool pipelines_create(struct dev *d)
{
    if (!d->sampler && d->CreateSampler(d->handle, &sampler_info, NULL, &d->sampler) != VK_SUCCESS)
        return false;
    for (int p = 0; p < NPIPE; p++) {
        if (d->pipe[p])
            continue;
        const struct pipe_spec *s = &pipe_specs[p];
        VkDescriptorSetLayoutBinding b[sizeof(s->types) / sizeof(*s->types)];
        for (uint32_t i = 0; i < s->n; i++)
            b[i] = (VkDescriptorSetLayoutBinding){ i, s->types[i], 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL };
        VkDescriptorSetLayoutCreateInfo dci = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = s->n,
            .pBindings = b,
        };
        if (!d->dsl[p] && d->CreateDescriptorSetLayout(d->handle, &dci, NULL, &d->dsl[p]) != VK_SUCCESS)
            return false;
        VkPushConstantRange pr = { VK_SHADER_STAGE_COMPUTE_BIT, 0, PUSH_SIZE };
        VkPipelineLayoutCreateInfo lci = {
            .sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1,
            .pSetLayouts = &d->dsl[p],
            .pushConstantRangeCount = 1,
            .pPushConstantRanges = &pr,
        };
        if (!d->layout[p] && d->CreatePipelineLayout(d->handle, &lci, NULL, &d->layout[p]) != VK_SUCCESS)
            return false;
        VkShaderModuleCreateInfo mci = {
            .sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            .codeSize = s->size,
            .pCode = s->code,
        };
        VkShaderModule mod;
        if (d->CreateShaderModule(d->handle, &mci, NULL, &mod) != VK_SUCCESS)
            return false;
        VkExtent2D g = pipe_group(p, d->wide_x);
        VkSpecializationInfo spec = { 2, group_spec_map, sizeof(g), &g };
        VkComputePipelineCreateInfo pci = {
            .sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {
                .sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                .stage = VK_SHADER_STAGE_COMPUTE_BIT,
                .module = mod,
                .pName = "main",
                .pSpecializationInfo = s->wide ? &spec : NULL,
            },
            .layout = d->layout[p],
        };
        VkResult r = d->CreateComputePipelines(d->handle, VK_NULL_HANDLE, 1, &pci, NULL, &d->pipe[p]);
        d->DestroyShaderModule(d->handle, mod, NULL);
        if (r != VK_SUCCESS)
            return false;
    }
    return true;
}

// The shared pipelines, created once; swapchains presenting from other threads may ask at once
static bool dev_pipelines(struct dev *d)
{
    static pthread_mutex_t pipes_lock = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_lock(&pipes_lock);
    if (!d->pipes_ready)
        d->pipes_ready = pipelines_create(d);
    bool ok = d->pipes_ready;
    pthread_mutex_unlock(&pipes_lock);
    return ok;
}

static void dev_free_pipelines(struct dev *d)
{
    for (int p = 0; p < NPIPE; p++) {
        if (d->pipe[p])
            d->DestroyPipeline(d->handle, d->pipe[p], NULL);
        if (d->layout[p])
            d->DestroyPipelineLayout(d->handle, d->layout[p], NULL);
        if (d->dsl[p])
            d->DestroyDescriptorSetLayout(d->handle, d->dsl[p], NULL);
    }
    if (d->sampler)
        d->DestroySampler(d->handle, d->sampler, NULL);
}

static VkImageView view_create(struct dev *d, VkImage image, VkFormat fmt, uint32_t level, uint32_t count)
{
    VkImageViewCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO,
        .image = image,
        .viewType = VK_IMAGE_VIEW_TYPE_2D,
        .format = fmt,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, level, count, 0, 1 },
    };
    VkImageView v = VK_NULL_HANDLE;
    d->CreateImageView(d->handle, &ci, NULL, &v);
    return v;
}

// Device-local memory if allowed, else any allowed type
static uint32_t mem_type(struct dev *d, uint32_t allowed)
{
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < d->mem.memoryTypeCount && type == UINT32_MAX; i++)
        if ((allowed & (1u << i)) && (d->mem.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT))
            type = i;
    for (uint32_t i = 0; i < d->mem.memoryTypeCount && type == UINT32_MAX; i++)
        if (allowed & (1u << i))
            type = i;
    return type;
}

static bool img_create(struct dev *d, struct img *im, VkFormat fmt, VkExtent2D size, uint32_t mips,
                       VkImageUsageFlags usage)
{
    VkImageCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
        .imageType = VK_IMAGE_TYPE_2D,
        .format = fmt,
        .extent = { size.width, size.height, 1 },
        .mipLevels = mips,
        .arrayLayers = 1,
        .samples = VK_SAMPLE_COUNT_1_BIT,
        .tiling = VK_IMAGE_TILING_OPTIMAL,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
    };
    if (d->CreateImage(d->handle, &ci, NULL, &im->image) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req;
    d->GetImageMemoryRequirements(d->handle, im->image, &req);
    uint32_t type = mem_type(d, req.memoryTypeBits);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = type,
    };
    if (type == UINT32_MAX || d->AllocateMemory(d->handle, &ai, NULL, &im->mem) != VK_SUCCESS ||
        d->BindImageMemory(d->handle, im->image, im->mem, 0) != VK_SUCCESS)
        return false;
    im->view = view_create(d, im->image, fmt, 0, mips);
    return im->view != VK_NULL_HANDLE;
}

static bool buffer_create(struct dev *d, VkBuffer *buf, VkDeviceMemory *mem, VkDeviceSize size,
                          VkBufferUsageFlags usage)
{
    VkBufferCreateInfo ci = { .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size, .usage = usage };
    if (d->CreateBuffer(d->handle, &ci, NULL, buf) != VK_SUCCESS)
        return false;
    VkMemoryRequirements req;
    d->GetBufferMemoryRequirements(d->handle, *buf, &req);
    uint32_t type = mem_type(d, req.memoryTypeBits);
    VkMemoryAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = type,
    };
    return type != UINT32_MAX && d->AllocateMemory(d->handle, &ai, NULL, mem) == VK_SUCCESS &&
           d->BindBufferMemory(d->handle, *buf, *mem, 0) == VK_SUCCESS;
}

static void img_free(struct dev *d, struct img *im)
{
    if (im->view)
        d->DestroyImageView(d->handle, im->view, NULL);
    if (im->image)
        d->DestroyImage(d->handle, im->image, NULL);
    if (im->mem)
        d->FreeMemory(d->handle, im->mem, NULL);
    *im = (struct img){ 0 };
}

// A descriptor set for pipeline `pipe`, binding views[i] to binding i; storage buffer
// bindings (the last ones) get the swapchain's scene-cut counter.
static VkDescriptorSet ds_make(struct swapchain *sc, int pipe, const VkImageView *views)
{
    struct dev *d = sc->dev;
    const struct pipe_spec *p = &pipe_specs[pipe];
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .descriptorPool = sc->dpool,
        .descriptorSetCount = 1,
        .pSetLayouts = &d->dsl[pipe],
    };
    if (d->AllocateDescriptorSets(d->handle, &ai, &set) != VK_SUCCESS)
        return VK_NULL_HANDLE;
    VkDescriptorImageInfo ii[MAX_BINDINGS];
    VkDescriptorBufferInfo bi = { sc->cut, 0, VK_WHOLE_SIZE };
    VkWriteDescriptorSet w[MAX_BINDINGS];
    for (uint32_t i = 0; i < p->n; i++) {
        bool buf = p->types[i] == VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        if (!buf)
            ii[i] = (VkDescriptorImageInfo){ d->sampler, views[i], VK_IMAGE_LAYOUT_GENERAL };
        w[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = set,
            .dstBinding = i,
            .descriptorCount = 1,
            .descriptorType = p->types[i],
            .pImageInfo = buf ? NULL : &ii[i],
            .pBufferInfo = buf ? &bi : NULL,
        };
    }
    d->UpdateDescriptorSets(d->handle, p->n, w, 0, NULL);
    return set;
}

static void sc_idle(struct swapchain *sc)
{
    struct dev *d = sc->dev;
    for (int i = 0; i < RING; i++) {
        struct frame *f = &sc->frames[i];
        if (f->pending)
            d->WaitForFences(d->handle, 1, &f->fence, VK_TRUE, UINT64_MAX);
        f->pending = false;
    }
}

static void burst_free(struct swapchain *sc);
static void rec_free(struct swapchain *sc);

static void ring_free(struct swapchain *sc)
{
    struct dev *d = sc->dev;
    VkDevice dev = d->handle;
    sc_idle(sc);
    for (int i = 0; i < RING; i++) {
        struct frame *f = &sc->frames[i];
        if (f->fence)
            d->DestroyFence(dev, f->fence, NULL);
        for (int k = 0; k < MAX_GEN; k++) {
            if (f->acquired[k])
                d->DestroySemaphore(dev, f->acquired[k], NULL);
        }
        *f = (struct frame){ 0 };
    }
    if (sc->burst.buf || sc->burst.cmd[0])
        burst_free(sc);
    if (sc->rec)
        rec_free(sc);
    if (sc->pool)
        d->DestroyCommandPool(dev, sc->pool, NULL);
    if (sc->queries)
        d->DestroyQueryPool(dev, sc->queries, NULL);
    sc->pool = VK_NULL_HANDLE;
    sc->queries = VK_NULL_HANDLE;
    sc->ring_built = false;
}

static void flow_free(struct swapchain *sc)
{
    struct dev *d = sc->dev;
    VkDevice dev = d->handle;
    sc_idle(sc);
    if (sc->dpool)
        d->DestroyDescriptorPool(dev, sc->dpool, NULL);
    for (int s = 0; s < 2; s++)
        for (int l = 0; l < MAX_LEVELS; l++)
            if (sc->pyr_level[s][l])
                d->DestroyImageView(dev, sc->pyr_level[s][l], NULL);
    for (int s = 0; s < 2; s++) {
        img_free(d, &sc->hist[s]);
        img_free(d, &sc->pyr[s]);
        img_free(d, &sc->mvf[s]);
    }
    for (int l = 0; l < MAX_LEVELS; l++)
        img_free(d, &sc->mvl[l]);
    img_free(d, &sc->slide[0]);
    img_free(d, &sc->slide[1]);
    for (int k = 0; k < MAX_GEN; k++)
        img_free(d, &sc->out[k]);
    img_free(d, &sc->still);
    if (sc->cut)
        d->DestroyBuffer(dev, sc->cut, NULL);
    if (sc->cut_mem)
        d->FreeMemory(dev, sc->cut_mem, NULL);
    sc->cut = VK_NULL_HANDLE;
    sc->cut_mem = VK_NULL_HANDLE;
    sc->dpool = VK_NULL_HANDLE;
    memset(sc->pyr_level, 0, sizeof(sc->pyr_level));
    sc->flow_built = false;
}

static void sc_free(struct swapchain *sc)
{
    flow_free(sc);
    ring_free(sc);
}

// With the swapchain itself. The present semaphores outlive sc_free: queued presents may still
// wait on them when the ring is rebuilt.
static void sc_destroy(struct swapchain *sc)
{
    sc_free(sc);
    for (uint32_t i = 0; i < sc->nimages; i++)
        if (sc->present_sems[i])
            sc->dev->DestroySemaphore(sc->dev->handle, sc->present_sems[i], NULL);
    free(sc->images);
    free(sc->present_sems);
    free(sc);
}

static bool ring_build(struct swapchain *sc, uint32_t family)
{
    struct dev *d = sc->dev;
    VkDevice dev = d->handle;
    sc->ring_built = true;  // from here on ring_free cleans up whatever got created
    sc->family = family;
    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = family,
    };
    if (d->CreateCommandPool(dev, &pci, NULL, &sc->pool) != VK_SUCCESS)
        return false;
    VkSemaphoreCreateInfo semi = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    for (int i = 0; i < RING; i++) {
        struct frame *f = &sc->frames[i];
        VkCommandBufferAllocateInfo ai = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            .commandPool = sc->pool,
            .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            .commandBufferCount = 1,
        };
        if (d->AllocateCommandBuffers(dev, &ai, &f->cmd) != VK_SUCCESS ||
            d->set_loader_data(dev, f->cmd) != VK_SUCCESS ||
            d->CreateFence(dev, &fi, NULL, &f->fence) != VK_SUCCESS)
            return false;
        for (int k = 0; k < MAX_GEN; k++)
            if (d->CreateSemaphore(dev, &semi, NULL, &f->acquired[k]) != VK_SUCCESS)
                return false;
    }
    for (uint32_t i = 0; i < sc->nimages; i++)  // kept from an earlier ring
        if (!sc->present_sems[i] && d->CreateSemaphore(dev, &semi, NULL, &sc->present_sems[i]) != VK_SUCCESS)
            return false;
    if (d->families[family].timestampValidBits) {
        VkQueryPoolCreateInfo qci = {
            .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = NTS * RING,
        };
        d->CreateQueryPool(dev, &qci, NULL, &sc->queries);
    }
    return true;
}

static bool flow_build(struct swapchain *sc, float flow_scale)
{
    struct dev *d = sc->dev;
    VkDevice dev = d->handle;
    sc->flow_built = true;  // from here on flow_free cleans up whatever got created
    sc->flow_scale = flow_scale;
    if (!dev_pipelines(d))
        return false;

    VkExtent2D full = sc->extent;
    sc->levels = flow_geometry(full, flow_scale, sc->luma, sc->mv);
    VkExtent2D l0 = sc->luma[0];

    // History holds raw copies of the swapchain's 32-bit pixels, whatever their channel order
    // or encoding. Generated frames are R32_UINT that synth.comp packs in the swapchain's
    // layout: a raw copy back, and no optional storage format needed.
    const VkFormat color = VK_FORMAT_R8G8B8A8_UNORM, vec = VK_FORMAT_R16G16B16A16_SFLOAT;
    const VkImageUsageFlags rw = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    for (int s = 0; s < 2; s++) {
        if (!img_create(d, &sc->hist[s], sc->hist_format, full, 1,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) ||
            !img_create(d, &sc->pyr[s], color, l0, sc->levels, rw) ||
            !img_create(d, &sc->mvf[s], vec, sc->mv[0], 1, rw))
            return false;
        for (uint32_t l = 0; l < sc->levels; l++)
            if (!(sc->pyr_level[s][l] = view_create(d, sc->pyr[s].image, color, l, 1)))
                return false;
    }
    for (uint32_t l = 0; l < sc->levels; l++)
        if (!img_create(d, &sc->mvl[l], vec, sc->mv[l], 1, rw))
            return false;
    for (int s = 0; s < 2; s++)
        if (!img_create(d, &sc->slide[s], vec, sc->mv[0], 1, rw))
            return false;
    for (int k = 0; k < MAX_GEN; k++)
        if (!img_create(d, &sc->out[k], VK_FORMAT_R32_UINT, full, 1, VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
            return false;
    if (!img_create(d, &sc->still, color, full, 1, rw))  // RGBA8: a storage format every GPU has
        return false;

    if (!buffer_create(d, &sc->cut, &sc->cut_mem, 16,
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                           VK_BUFFER_USAGE_TRANSFER_SRC_BIT))
        return false;

    VkDescriptorPoolSize sizes[] = {
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 2 * (1 + MAX_LEVELS + 4 * MAX_LEVELS + 1 + 2 + 4 + 5 * MAX_GEN) },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 2 * (1 + MAX_LEVELS + MAX_LEVELS + 1 + 1 + 1 + MAX_GEN) },
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2 * (1 + 1 + MAX_GEN) },
    };
    VkDescriptorPoolCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2 * (1 + MAX_LEVELS + MAX_LEVELS + 1 + 1 + 1 + MAX_GEN),
        .poolSizeCount = 3,
        .pPoolSizes = sizes,
    };
    if (d->CreateDescriptorPool(dev, &dci, NULL, &sc->dpool) != VK_SUCCESS)
        return false;
    // Sets per history slot c (the slot the current frame is in; c ^ 1 holds the previous)
    for (int c = 0; c < 2; c++) {
        int p = c ^ 1;
        bool ok = (sc->ds_luma[c] = ds_make(sc, P_LUMA, (VkImageView[]){ sc->hist[c].view, sc->pyr_level[c][0] }));
        for (uint32_t l = 1; l < sc->levels; l++)
            ok = ok && (sc->ds_down[c][l] = ds_make(sc, P_DOWN, (VkImageView[]){ sc->pyr[c].view, sc->pyr_level[c][l] }));
        for (uint32_t l = 0; l < sc->levels; l++) {
            // the coarsest level has no level below; bind something valid it won't read
            VkImageView coarse = l + 1 < sc->levels ? sc->mvl[l + 1].view : sc->mvf[p].view;
            ok = ok && (sc->ds_motion[c][l] = ds_make(sc, P_MOTION, (VkImageView[]){
                            sc->pyr[p].view, sc->pyr[c].view, coarse, sc->mvf[p].view, sc->mvl[l].view }));
        }
        ok = ok && (sc->ds_filter[c] = ds_make(sc, P_FILTER, (VkImageView[]){ sc->mvl[0].view, sc->mvf[c].view }));
        ok = ok && (sc->ds_still[c] = ds_make(sc, P_STILL, (VkImageView[]){ sc->hist[p].view, sc->hist[c].view, sc->still.view }));
        ok = ok && (sc->ds_slide[c] = ds_make(sc, P_SLIDE, (VkImageView[]){ sc->hist[p].view, sc->hist[c].view, sc->mvf[c].view, sc->slide[p].view, sc->slide[c].view,
                            VK_NULL_HANDLE }));
        for (int k = 0; k < MAX_GEN; k++)
            ok = ok && (sc->ds_synth[c][k] = ds_make(sc, P_SYNTH, (VkImageView[]){
                            sc->hist[p].view, sc->hist[c].view, sc->mvf[c].view, sc->out[k].view, VK_NULL_HANDLE, sc->still.view,
                            sc->slide[c].view }));
        if (!ok)
            return false;
    }
    sc->cur = 0;
    sc->have_prev = sc->have_mv = false;
    sc->fresh = true;
    sc->still_kept = false;
    sc->slide_kept[0] = sc->slide_kept[1] = false;
    say("%ux%u: motion at %ux%u, %u levels", full.width, full.height, l0.width, l0.height, sc->levels);
    return true;
}

// ---------- per-present work ----------

static void barrier(struct dev *d, VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags sa,
                    VkPipelineStageFlags dst, VkAccessFlags da)
{
    VkMemoryBarrier b = { .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, .srcAccessMask = sa, .dstAccessMask = da };
    d->CmdPipelineBarrier(cmd, src, dst, 0, 1, &b, 0, NULL, 0, NULL);
}

static VkImageMemoryBarrier layout_change(VkImage image, VkImageLayout from, VkImageLayout to,
                                          VkAccessFlags sa, VkAccessFlags da)
{
    return (VkImageMemoryBarrier){
        .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
        .srcAccessMask = sa,
        .dstAccessMask = da,
        .oldLayout = from,
        .newLayout = to,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .image = image,
        .subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1 },
    };
}

static void image_barrier(struct dev *d, VkCommandBuffer cmd, VkPipelineStageFlags src,
                          VkPipelineStageFlags dst, VkImageMemoryBarrier b)
{
    d->CmdPipelineBarrier(cmd, src, dst, 0, 0, NULL, 0, NULL, 1, &b);
}

static void compute_to_compute(struct dev *d, VkCommandBuffer cmd)
{
    barrier(d, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
}

static void run(struct dev *d, VkCommandBuffer cmd, int pipe, VkDescriptorSet set, const void *push,
                uint32_t push_size, VkExtent2D size)
{
    d->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->pipe[pipe]);
    d->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, d->layout[pipe], 0, 1, &set, 0, NULL);
    if (push_size)
        d->CmdPushConstants(cmd, d->layout[pipe], VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size, push);
    VkExtent2D g = pipe_group(pipe, d->wide_x);
    d->CmdDispatch(cmd, (size.width + g.width - 1) / g.width, (size.height + g.height - 1) / g.height, 1);
}

static void rec_copy(struct swapchain *sc, VkCommandBuffer cmd, int slot, uint32_t ngen);

// Record one present's work: history copy and pyramid always (the next frame needs them),
// motion and ngen generated frames into the acquired images acq[] when there are any.
static void record(struct swapchain *sc, VkCommandBuffer cmd, int slot, uint32_t idx,
                   const uint32_t *acq, uint32_t ngen, bool flow)
{
    struct dev *d = sc->dev;
    int c = sc->cur;
    VkExtent2D full = sc->extent;
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    d->BeginCommandBuffer(cmd, &bi);
    if (sc->queries) {
        d->CmdResetQueryPool(cmd, sc->queries, NTS * slot, NTS);
        d->CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, sc->queries, NTS * slot + TS_START);
    }
#define STAMP(ts) \
    do { \
        if (sc->queries) \
            d->CmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, sc->queries, NTS * slot + (ts)); \
    } while (0)

    if (sc->fresh) {
        // all our images live in GENERAL
        struct img *all[] = { &sc->hist[0], &sc->hist[1], &sc->pyr[0], &sc->pyr[1], &sc->mvf[0], &sc->mvf[1],
                              &sc->out[0], &sc->out[1], &sc->still, &sc->slide[0], &sc->slide[1] };
        _Static_assert(MAX_GEN == 2, "out[] list above");
        VkImageMemoryBarrier b[sizeof(all) / sizeof(*all) + MAX_LEVELS];
        uint32_t n = 0;
        for (size_t i = 0; i < sizeof(all) / sizeof(*all); i++)
            b[n++] = layout_change(all[i]->image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        for (uint32_t l = 0; l < sc->levels; l++)
            b[n++] = layout_change(sc->mvl[l].image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        d->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                              VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, NULL,
                              0, NULL, n, b);
        sc->fresh = false;
    } else {
        // earlier presents' reads and writes of the slot and images reused now
        barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                    VK_ACCESS_SHADER_WRITE_BIT);
    }

    // 1. the game's frame into history
    VkImageCopy region = {
        .srcSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .dstSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .extent = { full.width, full.height, 1 },
    };
    image_barrier(d, cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                  layout_change(sc->images[idx], VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, 0, VK_ACCESS_TRANSFER_READ_BIT));
    d->CmdCopyImage(cmd, sc->images[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, sc->hist[c].image,
                    VK_IMAGE_LAYOUT_GENERAL, 1, &region);
    image_barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                  layout_change(sc->images[idx], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, 0, 0));
    if (ngen && flow)
        d->CmdFillBuffer(cmd, sc->cut, 0, VK_WHOLE_SIZE, 0);  // filter.comp counts afresh
    barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);

    // 2. its luma pyramid
    int32_t bgr = sc->bgr;
    run(d, cmd, P_LUMA, sc->ds_luma[c], &bgr, sizeof(bgr), sc->luma[0]);
    for (uint32_t l = 1; l < sc->levels; l++) {
        compute_to_compute(d, cmd);
        int32_t src = l - 1;
        run(d, cmd, P_DOWN, sc->ds_down[c][l], &src, sizeof(src), sc->luma[l]);
    }
    compute_to_compute(d, cmd);
    STAMP(TS_PYRAMID);

    if (ngen) {
        // 3. motion, coarse to fine, then the median filter into mvf[c]
        if (flow) {
            for (int l = sc->levels - 1; l >= 0; l--) {
                struct motion_pc pc = motion_push(sc->luma, sc->mv, sc->levels, l, sc->have_mv);
                run(d, cmd, P_MOTION, sc->ds_motion[c][l], &pc, sizeof(pc), sc->mv[l]);
                compute_to_compute(d, cmd);
            }
            run(d, cmd, P_FILTER, sc->ds_filter[c], NULL, 0, sc->mv[0]);
            int32_t keep = sc->still_kept;
            run(d, cmd, P_STILL, sc->ds_still[c], &keep, sizeof(keep), full);
            sc->still_kept = true;
            compute_to_compute(d, cmd);
            struct slide_pc spc = slide_push(full, sc->luma, (uint32_t)sc->count, sc->slide_kept[c ^ 1]);
            run(d, cmd, P_SLIDE, sc->ds_slide[c], &spc, sizeof(spc), sc->mv[0]);
            sc->slide_kept[c] = true;
            compute_to_compute(d, cmd);
        }
        STAMP(TS_MOTION);

        // 4. the in-between frames, evenly spaced however many spare images there were
        for (uint32_t k = 0; k < ngen; k++) {
            struct synth_pc pc = synth_push(full, sc->luma, sc->mv, (k + 1.0f) / (ngen + 1), flow,
                                            sc->hist_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32);
            run(d, cmd, P_SYNTH, sc->ds_synth[c][k], &pc, sizeof(pc), full);
        }
        STAMP(TS_SYNTH);
        barrier(d, cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        for (uint32_t k = 0; k < ngen; k++) {
            VkImage dst = sc->images[acq[k]];
            image_barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          layout_change(dst, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
                                        VK_ACCESS_TRANSFER_WRITE_BIT));
            d->CmdCopyImage(cmd, sc->out[k].image, VK_IMAGE_LAYOUT_GENERAL, dst,
                            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
            image_barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                          layout_change(dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                                        VK_ACCESS_TRANSFER_WRITE_BIT, 0));
        }
    }

    if (!ngen) {
        STAMP(TS_MOTION);
        STAMP(TS_SYNTH);
    }
    STAMP(TS_OUTPUT);
#undef STAMP
    if (sc->rec)
        rec_copy(sc, cmd, slot, ngen);
    d->EndCommandBuffer(cmd);
}

// w x h raw swapchain pixels (RGBA8 or A2B10G10R10, maybe BGR) as an 8-bit PPM
static bool ppm(const char *path, const uint32_t *p, uint32_t w, uint32_t h, bool ten, bool bgr)
{
    FILE *o = fopen(path, "wb");
    uint8_t *row = malloc((size_t)w * 3);
    bool ok = o && row && fprintf(o, "P6\n%u %u\n255\n", w, h) > 0;
    for (uint32_t y = 0; ok && y < h; y++) {
        for (uint32_t x = 0; x < w; x++) {
            uint32_t v = p[(size_t)w * y + x];
            uint8_t c[3] = { v, v >> 8, v >> 16 };
            if (ten)
                c[0] = (v & 1023) >> 2, c[1] = ((v >> 10) & 1023) >> 2, c[2] = ((v >> 20) & 1023) >> 2;
            row[3 * x] = c[bgr ? 2 : 0];
            row[3 * x + 1] = c[1];
            row[3 * x + 2] = c[bgr ? 0 : 2];
        }
        ok = fwrite(row, 3, w, o) == w;
    }
    free(row);
    if (o && fclose(o))
        ok = false;
    return ok;
}

static void write_ppm(struct swapchain *sc, const char *path, const uint32_t *p)
{
    ppm(path, p, sc->extent.width, sc->extent.height, sc->hist_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32, sc->bgr);
}

static void burst_free(struct swapchain *sc)
{
    struct dev *d = sc->dev;
    VkDevice dev = d->handle;
    for (uint32_t i = 0; i < MAX_BURST; i++) {
        if (sc->burst.fence[i]) {
            if (i < sc->burst.i)  // submitted; the others never signal
                d->WaitForFences(dev, 1, &sc->burst.fence[i], VK_TRUE, UINT64_MAX);
            d->DestroyFence(dev, sc->burst.fence[i], NULL);
        }
        if (sc->burst.cmd[i])
            d->FreeCommandBuffers(dev, sc->pool, 1, &sc->burst.cmd[i]);
    }
    if (sc->burst.buf)
        d->DestroyBuffer(dev, sc->burst.buf, NULL);
    if (sc->burst.mem)
        d->FreeMemory(dev, sc->burst.mem, NULL);  // unmaps
    memset(&sc->burst, 0, sizeof(sc->burst));
}

// Debugging: n real frames in a row go to <dir>/kettle-fg-real-<present>.ppm, for test cases
// with the truth for a generated frame (every other real frame, generated from the two around
// it). Copied on the GPU as they come and written out after the last, so the game isn't held
// up between them (a game moving things by the time that passed would show a stall as a jump).
static void burst_start(struct swapchain *sc, uint32_t n, const char *dir)
{
    struct dev *d = sc->dev;
    VkDevice dev = d->handle;
    if (n > MAX_BURST)
        n = MAX_BURST;
    VkDeviceSize one = (VkDeviceSize)sc->extent.width * sc->extent.height * 4;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = one * n,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    VkMemoryRequirements req;
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    snprintf(sc->burst.dir, sizeof(sc->burst.dir), "%s", dir);
    if (d->CreateBuffer(dev, &bci, NULL, &sc->burst.buf) != VK_SUCCESS)
        goto fail;
    d->GetBufferMemoryRequirements(dev, sc->burst.buf, &req);
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
                                .memoryTypeIndex = UINT32_MAX };
    for (uint32_t i = 0; i < d->mem.memoryTypeCount && ai.memoryTypeIndex == UINT32_MAX; i++)
        if ((req.memoryTypeBits & (1u << i)) && (d->mem.memoryTypes[i].propertyFlags & host) == host)
            ai.memoryTypeIndex = i;
    if (ai.memoryTypeIndex == UINT32_MAX || d->AllocateMemory(dev, &ai, NULL, &sc->burst.mem) != VK_SUCCESS ||
        d->BindBufferMemory(dev, sc->burst.buf, sc->burst.mem, 0) != VK_SUCCESS ||
        d->MapMemory(dev, sc->burst.mem, 0, VK_WHOLE_SIZE, 0, (void **)&sc->burst.px) != VK_SUCCESS)
        goto fail;
    VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = sc->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    for (uint32_t i = 0; i < n; i++)
        if (d->AllocateCommandBuffers(dev, &cai, &sc->burst.cmd[i]) != VK_SUCCESS ||
            d->set_loader_data(dev, sc->burst.cmd[i]) != VK_SUCCESS ||
            d->CreateFence(dev, &fi, NULL, &sc->burst.fence[i]) != VK_SUCCESS)
            goto fail;
    sc->burst.n = n;
    return;
fail:
    say("burst of %u frames to %s: out of memory", n, dir);
    burst_free(sc);
}

// The frame just rendered (hist[cur], written by commands already submitted to this queue)
static void burst_capture(struct swapchain *sc, VkQueue queue)
{
    struct dev *d = sc->dev;
    uint32_t i = sc->burst.i, w = sc->extent.width, h = sc->extent.height;
    VkCommandBuffer cmd = sc->burst.cmd[i];
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    d->BeginCommandBuffer(cmd, &bi);
    barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferImageCopy r = {
        .bufferOffset = (VkDeviceSize)w * h * 4 * i,
        .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
        .imageExtent = { w, h, 1 },
    };
    d->CmdCopyImageToBuffer(cmd, sc->hist[sc->cur].image, VK_IMAGE_LAYOUT_GENERAL, sc->burst.buf, 1, &r);
    barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_HOST_READ_BIT);
    d->EndCommandBuffer(cmd);
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    if (d->QueueSubmit(queue, 1, &si, sc->burst.fence[i]) != VK_SUCCESS) {
        burst_free(sc);
        return;
    }
    if (++sc->burst.i < sc->burst.n)
        return;
    d->WaitForFences(d->handle, sc->burst.n, sc->burst.fence, VK_TRUE, UINT64_MAX);
    for (uint32_t k = 0; k < sc->burst.n; k++) {
        char path[1100];
        snprintf(path, sizeof(path), "%s/kettle-fg-real-%llu.ppm", sc->burst.dir,
                 (unsigned long long)(sc->count - sc->burst.n + 1 + k));
        write_ppm(sc, path, sc->burst.px + (size_t)w * h * k);
    }
    say("captured %u real frames in a row to %s", sc->burst.n, sc->burst.dir);
    burst_free(sc);
}

// Debugging: the previous frame, the generated ones and the current frame go to
// <dir>/kettle-fg-<present>-<i>.ppm. Taken at present KETTLE_FG_DUMP_FRAME (default 300) with
// KETTLE_FG_DUMP=<dir>, or at the next present after the game's settings file gains (or is
// rewritten with) a `dump = <dir>` line: no restart needed.
static void dump(struct swapchain *sc, struct frame *f, VkQueue queue, uint32_t ngen, const char *dir)
{
    struct dev *d = sc->dev;
    VkDevice dev = d->handle;
    uint32_t w = sc->extent.width, h = sc->extent.height, n = ngen + 2;
    VkImage src[MAX_GEN + 2];
    src[0] = sc->hist[sc->cur ^ 1].image;
    for (uint32_t k = 0; k < ngen; k++)
        src[k + 1] = sc->out[k].image;
    src[ngen + 1] = sc->hist[sc->cur].image;

    VkDeviceSize one = (VkDeviceSize)w * h * 4;
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = one * n + 16,  // + the scene-cut counter
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    uint32_t *px = NULL;
    VkMemoryRequirements req;
    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    if (d->CreateBuffer(dev, &bci, NULL, &buf) != VK_SUCCESS)
        goto out;
    d->GetBufferMemoryRequirements(dev, buf, &req);
    VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
                                .memoryTypeIndex = UINT32_MAX };
    for (uint32_t i = 0; i < d->mem.memoryTypeCount && ai.memoryTypeIndex == UINT32_MAX; i++)
        if ((req.memoryTypeBits & (1u << i)) && (d->mem.memoryTypes[i].propertyFlags & host) == host)
            ai.memoryTypeIndex = i;
    VkCommandBufferAllocateInfo cai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = sc->pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkFenceCreateInfo fi = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (ai.memoryTypeIndex == UINT32_MAX || d->AllocateMemory(dev, &ai, NULL, &mem) != VK_SUCCESS ||
        d->BindBufferMemory(dev, buf, mem, 0) != VK_SUCCESS ||
        d->MapMemory(dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&px) != VK_SUCCESS ||
        d->AllocateCommandBuffers(dev, &cai, &cmd) != VK_SUCCESS || d->set_loader_data(dev, cmd) != VK_SUCCESS ||
        d->CreateFence(dev, &fi, NULL, &fence) != VK_SUCCESS)
        goto out;

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
        .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
    };
    d->BeginCommandBuffer(cmd, &bi);
    barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    for (uint32_t i = 0; i < n; i++) {
        VkBufferImageCopy r = {
            .bufferOffset = one * i,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageExtent = { w, h, 1 },
        };
        d->CmdCopyImageToBuffer(cmd, src[i], VK_IMAGE_LAYOUT_GENERAL, buf, 1, &r);
    }
    VkBufferCopy cr = { 0, one * n, 4 };
    d->CmdCopyBuffer(cmd, sc->cut, buf, 1, &cr);
    barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_HOST_READ_BIT);
    d->EndCommandBuffer(cmd);
    VkSubmitInfo si = { .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cmd };
    d->WaitForFences(dev, 1, &f->fence, VK_TRUE, UINT64_MAX);
    if (d->QueueSubmit(queue, 1, &si, fence) != VK_SUCCESS)
        goto out;
    d->WaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX);

    for (uint32_t i = 0; i < n; i++) {
        char path[1100];
        snprintf(path, sizeof(path), "%s/kettle-fg-%llu-%u.ppm", dir, (unsigned long long)sc->count, i);
        write_ppm(sc, path, px + (size_t)w * h * i);
    }
    say("dumped %u frames of present %llu to %s (%u of %u blocks unmatched)", n, (unsigned long long)sc->count, dir,
        px[(size_t)w * h * n], sc->mv[0].width * sc->mv[0].height);
out:
    if (fence)
        d->DestroyFence(dev, fence, NULL);
    if (cmd)
        d->FreeCommandBuffers(dev, sc->pool, 1, &cmd);
    if (buf)
        d->DestroyBuffer(dev, buf, NULL);
    if (mem)
        d->FreeMemory(dev, mem, NULL);  // unmaps
}

// ---------- recording ----------

// Debugging: every frame shown for `record = <s>` seconds (with `dump = <dir>`, at the next
// present after the settings file asks), real and generated alike, in the order they are shown:
// <dir>/kettle-fg-rec-<n>.ppm from 00000, and <dir>/kettle-fg-rec.txt telling which is which and
// when each was queued for the display. Unlike dump, nothing waits: each present's commands copy
// its frames into host memory made for the whole recording when it starts, and a thread writes
// them out as their copies finish. So the frames are the ones the game would have shown anyway,
// at its own pace, flicker and judder included. `record_crop = WxH+X+Y` keeps a part of them,
// which saves memory (full frames are large: 20 MB each at 3440x1440) and disk time.
// `ffmpeg -framerate <hz> -i kettle-fg-rec-%05d.ppm -c:v ffv1 rec.mkv` makes a lossless video.
static void *rec_writer(void *arg)
{
    struct rec *r = arg;
    uint32_t w = r->crop.extent.width, h = r->crop.extent.height, i = 0;
    bool ok = true;
    for (;;) {
        bool end = __atomic_load_n(&r->end, __ATOMIC_ACQUIRE);
        uint32_t ready = __atomic_load_n(&r->ready, __ATOMIC_ACQUIRE);
        if (ok && i < ready) {
            char path[600];
            snprintf(path, sizeof(path), "%s/kettle-fg-rec-%05u.ppm", r->dir, i);
            const uint8_t *p = r->px[i / r->per_chunk] + (i % r->per_chunk) * r->one;
            if (!(ok = ppm(path, (const uint32_t *)p, w, h, r->ten, r->bgr)))
                say("recording: can't write %s, stopped writing", path);
            i++;
            continue;
        }
        if (end && (!ok || i >= ready))
            break;
        nanosleep(&(struct timespec){ 0, 2000000 }, NULL);
    }
    char path[600];
    snprintf(path, sizeof(path), "%s/kettle-fg-rec.txt", r->dir);
    FILE *o = ok ? fopen(path, "w") : NULL;
    if (o) {
        fprintf(o, "# kettle-framegen recording of %ux%u+%d+%d, frames in the order shown\n", w, h,
                r->crop.offset.x, r->crop.offset.y);
        fprintf(o, "# frame present queued_ms kind (gen k/n: generated frame k of the n before the game's frame)\n");
        for (uint32_t k = 0; k < i; k++) {
            const struct rec_frame *f = &r->frames[k];
            fprintf(o, "%05u %llu %.3f ", k, (unsigned long long)f->present, f->t * 1e3);
            if (f->gen < f->ngen)
                fprintf(o, "gen %u/%u\n", f->gen + 1, f->ngen);
            else
                fprintf(o, "real\n");
        }
        if (fclose(o))
            ok = false;
    }
    if (ok)
        say("recording: wrote %u frames to %s", i, r->dir);
    __atomic_store_n(&r->done, true, __ATOMIC_RELEASE);
    return NULL;
}

static void rec_destroy(struct dev *d, struct rec *r)
{
    for (uint32_t k = 0; k < r->nchunks; k++) {
        if (r->buf && r->buf[k])
            d->DestroyBuffer(d->handle, r->buf[k], NULL);
        if (r->mem && r->mem[k])
            d->FreeMemory(d->handle, r->mem[k], NULL);  // unmaps
    }
    free(r->buf);
    free(r->mem);
    free(r->px);
    free(r->frames);
    free(r);
}

static float display_refresh(struct swapchain *sc, double t);

static void rec_start(struct swapchain *sc, const struct config *c)
{
    struct dev *d = sc->dev;
    VkDevice dev = d->handle;
    VkExtent2D e = sc->extent;
    VkRect2D crop = { { 0, 0 }, e };
    if (c->record_crop.extent.width) {
        crop = c->record_crop;
        crop.offset.x = crop.offset.x < 0 ? 0 : crop.offset.x >= (int32_t)e.width ? (int32_t)e.width - 1 : crop.offset.x;
        crop.offset.y = crop.offset.y < 0 ? 0 : crop.offset.y >= (int32_t)e.height ? (int32_t)e.height - 1 : crop.offset.y;
        if (crop.extent.width > e.width - crop.offset.x)
            crop.extent.width = e.width - crop.offset.x;
        if (crop.extent.height > e.height - crop.offset.y)
            crop.extent.height = e.height - crop.offset.y;
        if (!crop.extent.height)
            crop.extent.height = 1;
    }
    // Room for the frames FIFO can show in that time, at most half the memory heap
    float hz = c->refresh > 0             ? c->refresh
               : display_refresh(sc, now_s()) > 0 ? sc->timing_hz
               : sc->pace.hz_t >= 3.0     ? (float)(sc->pace.hz_shown / sc->pace.hz_t)
                                          : 240.0f;
    VkDeviceSize one = (VkDeviceSize)crop.extent.width * crop.extent.height * 4;
    double want = ceil(c->record * hz * 1.05) + MAX_GEN + 1;
    uint32_t per_chunk = one >= REC_CHUNK ? 1 : (uint32_t)(REC_CHUNK / one);
    struct rec *r = calloc(1, sizeof(*r));
    if (!r)
        return;
    snprintf(r->dir, sizeof(r->dir), "%s", c->dump);
    r->crop = crop;
    r->ten = sc->hist_format == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    r->bgr = sc->bgr;
    r->one = one;
    r->per_chunk = per_chunk;
    r->nchunks = (uint32_t)ceil(want / per_chunk);
    for (int s = 0; s < RING; s++)
        r->first[s] = UINT32_MAX;
    if (!(r->buf = calloc(r->nchunks, sizeof(*r->buf))) || !(r->mem = calloc(r->nchunks, sizeof(*r->mem))) ||
        !(r->px = calloc(r->nchunks, sizeof(*r->px)))) {
        rec_destroy(d, r);
        return;
    }
    // The writer reads every byte: cached memory (on ARM the cached kind often isn't coherent,
    // and its ready frames are invalidated), else coherent uncached
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = one * per_chunk,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
    };
    uint32_t type = UINT32_MAX, made = 0;
    VkDeviceSize limit = 0;
    for (; made < r->nchunks; made++) {
        if (d->CreateBuffer(dev, &bci, NULL, &r->buf[made]) != VK_SUCCESS)
            break;
        VkMemoryRequirements req;
        d->GetBufferMemoryRequirements(dev, r->buf[made], &req);
        if (type == UINT32_MAX) {
            static const VkMemoryPropertyFlags pick[] = {
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
            };
            for (size_t p = 0; p < sizeof(pick) / sizeof(*pick) && type == UINT32_MAX; p++)
                for (uint32_t i = 0; i < d->mem.memoryTypeCount && type == UINT32_MAX; i++)
                    if ((req.memoryTypeBits & (1u << i)) && (d->mem.memoryTypes[i].propertyFlags & pick[p]) == pick[p])
                        type = i;
            if (type == UINT32_MAX)
                break;
            r->coherent = d->mem.memoryTypes[type].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            r->chunk_size = req.size;
            limit = d->mem.memoryHeaps[d->mem.memoryTypes[type].heapIndex].size / 2;
        }
        if ((made + 1) * req.size > limit)
            break;
        VkMemoryAllocateInfo ai = { .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, .allocationSize = req.size,
                                    .memoryTypeIndex = type };
        void *px;
        if (d->AllocateMemory(dev, &ai, NULL, &r->mem[made]) != VK_SUCCESS)
            break;
        if (d->BindBufferMemory(dev, r->buf[made], r->mem[made], 0) != VK_SUCCESS ||
            d->MapMemory(dev, r->mem[made], 0, VK_WHOLE_SIZE, 0, &px) != VK_SUCCESS) {
            made++;  // freed below
            break;
        }
        r->px[made] = px;
    }
    // what was made in full, if not all: fewer frames
    while (made && !r->px[made - 1])
        made--;
    for (uint32_t k = made; k < r->nchunks; k++) {
        if (r->buf[k])
            d->DestroyBuffer(dev, r->buf[k], NULL);
        if (r->mem[k])
            d->FreeMemory(dev, r->mem[k], NULL);
        r->buf[k] = VK_NULL_HANDLE;
        r->mem[k] = VK_NULL_HANDLE;
    }
    r->nchunks = made;
    r->n = made * per_chunk;
    if (r->n > want)
        r->n = (uint32_t)want;
    if (r->n < MAX_GEN + 1 || !(r->frames = calloc(r->n, sizeof(*r->frames))) ||
        pthread_create(&r->thread, NULL, rec_writer, r)) {
        say("recording to %s: out of memory", r->dir);
        rec_destroy(d, r);
        return;
    }
    r->t0 = now_s();
    r->until = r->t0 + c->record;
    sc->rec = r;
    say("recording %.1f s of %ux%u+%d+%d to %s (room for %u frames, %.0f MB%s)", c->record, crop.extent.width,
        crop.extent.height, crop.offset.x, crop.offset.y, r->dir, r->n, (double)made * r->chunk_size / 1048576.0,
        r->n < want ? ", less than wanted" : "");
}

static void rec_stop(struct swapchain *sc, const char *why)
{
    struct rec *r = sc->rec;
    if (r->stopped)
        return;
    r->stopped = true;
    say("recording: %u frames in %.2f s%s%s, writing them out", r->used, now_s() - r->t0, why ? ", stopped: " : "",
        why ? why : "");
}

// This present's frames, shown in this order: the generated ones, then the game's own (hist[cur])
static void rec_copy(struct swapchain *sc, VkCommandBuffer cmd, int slot, uint32_t ngen)
{
    struct rec *r = sc->rec;
    struct dev *d = sc->dev;
    r->first[slot] = UINT32_MAX;
    if (!r->stopped && now_s() >= r->until)
        rec_stop(sc, NULL);
    else if (!r->stopped && r->used + ngen + 1 > r->n)
        rec_stop(sc, "out of room");
    if (r->stopped)
        return;
    r->first[slot] = r->used;
    barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_ACCESS_TRANSFER_READ_BIT);
    for (uint32_t k = 0; k <= ngen; k++) {
        uint32_t i = r->used++;
        VkBufferImageCopy reg = {
            .bufferOffset = (i % r->per_chunk) * r->one,
            .imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 },
            .imageOffset = { r->crop.offset.x, r->crop.offset.y, 0 },
            .imageExtent = { r->crop.extent.width, r->crop.extent.height, 1 },
        };
        d->CmdCopyImageToBuffer(cmd, k < ngen ? sc->out[k].image : sc->hist[sc->cur].image, VK_IMAGE_LAYOUT_GENERAL,
                                r->buf[i / r->per_chunk], 1, &reg);
        r->frames[i] = (struct rec_frame){ .present = sc->count, .gen = k, .ngen = ngen };
    }
    barrier(d, cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
            VK_ACCESS_HOST_READ_BIT);
}

// Hands the frames whose copies finished to the writer (all of them when idle: nothing in flight)
// and, once it wrote everything, frees the recording.
static void rec_poll(struct swapchain *sc, bool idle)
{
    struct rec *r = sc->rec;
    struct dev *d = sc->dev;
    uint32_t ready = r->used, old = r->ready;
    for (int s = 0; !idle && s < RING; s++) {
        struct frame *f = &sc->frames[s];
        if (r->first[s] < ready && f->pending && d->GetFenceStatus(d->handle, f->fence) != VK_SUCCESS)
            ready = r->first[s];
    }
    if (ready > old) {
        for (uint32_t k = old / r->per_chunk; !r->coherent && k <= (ready - 1) / r->per_chunk; k++) {
            uint32_t lo = old > k * r->per_chunk ? old - k * r->per_chunk : 0;
            uint32_t hi = ready < (k + 1) * r->per_chunk ? ready - k * r->per_chunk : r->per_chunk;
            VkDeviceSize at = lo * r->one / d->atom * d->atom, end = (hi * r->one + d->atom - 1) / d->atom * d->atom;
            VkMappedMemoryRange mr = { .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, .memory = r->mem[k], .offset = at,
                                       .size = end >= r->chunk_size ? VK_WHOLE_SIZE : end - at };
            d->InvalidateMappedMemoryRanges(d->handle, 1, &mr);
        }
        __atomic_store_n(&r->ready, ready, __ATOMIC_RELEASE);
    }
    if (r->stopped && ready == r->used)
        __atomic_store_n(&r->end, true, __ATOMIC_RELEASE);
    if (__atomic_load_n(&r->done, __ATOMIC_ACQUIRE)) {
        pthread_join(r->thread, NULL);
        rec_destroy(d, r);
        sc->rec = NULL;
    }
}

// The swapchain goes (or its queue family changes): what was recorded is written out first
static void rec_free(struct swapchain *sc)
{
    struct rec *r = sc->rec;
    sc_idle(sc);
    rec_stop(sc, "the swapchain went");
    rec_poll(sc, true);
    if (sc->rec) {
        if (r->ready > 0)
            say("recording: waiting for the rest to be written");
        pthread_join(r->thread, NULL);
        rec_destroy(sc->dev, r);
        sc->rec = NULL;
    }
}

static void stats(struct swapchain *sc, int slot, int multiplier, bool low)
{
    struct dev *d = sc->dev;
    uint64_t ts[NTS];
    if (!sc->queries || d->GetQueryPoolResults(d->handle, sc->queries, NTS * slot, NTS, sizeof(ts), ts,
                                               sizeof(ts[0]), VK_QUERY_RESULT_64_BIT) != VK_SUCCESS)
        return;
    uint32_t bits = d->families[sc->family].timestampValidBits;
    uint64_t mask = bits >= 64 ? UINT64_MAX : (1ull << bits) - 1;
    double ms = d->ts_period * 1e-6;
    sc->gpu_ms[0] += ((ts[NTS - 1] - ts[0]) & mask) * ms;
    for (int i = 1; i < NTS; i++)
        sc->gpu_ms[i] += ((ts[i] - ts[i - 1]) & mask) * ms;
    sc->gpu_n++;
    double t = now_s();
    if (t - sc->stat_t >= 2.0) {
        double n = sc->gpu_n;
        if (sc->stat_t > 0)
            say("%.1f rendered fps, %.1f shown (%dx): %.2f ms GPU per rendered frame = copy+pyramid %.2f, "
                "motion %.2f, generate %.2f, output %.2f",
                n / (t - sc->stat_t), sc->shown / (t - sc->stat_t), multiplier, sc->gpu_ms[0] / n,
                sc->gpu_ms[TS_PYRAMID] / n, sc->gpu_ms[TS_MOTION] / n, sc->gpu_ms[TS_SYNTH] / n,
                sc->gpu_ms[TS_OUTPUT] / n);
        if (sc->lat_n)
            say("latency: the previous frame wasn't shown yet at %.0f%% of presents%s", 100.0 * sc->lat_behind / sc->lat_n,
                low ? "" : " (latency = low would hold the game there)");
        if (low && sc->lat_n)
            say("latency = low: waited %.2f ms per present", 1000.0 * sc->lat_wait / sc->lat_n);
        if (sc->space_n)
            say("space: waited %.2f ms per present", 1000.0 * sc->space_slept / sc->space_n);
        sc->space_slept = 0;
        sc->space_n = 0;
        sc->lat_n = sc->lat_behind = 0;
        sc->lat_wait = 0;
        sc->stat_t = t;
        memset(sc->gpu_ms, 0, sizeof(sc->gpu_ms));
        sc->gpu_n = sc->shown = 0;
    }
}

// The display's refresh rate from VK_EXT_present_timing, asked at most once a second (it changes
// with the display mode); 0 until the display tells or where the device can't.
static float display_refresh(struct swapchain *sc, double t)
{
#ifdef VK_EXT_present_timing
    struct dev *d = sc->dev;
    if (sc->timing && t >= sc->timing_at) {
        sc->timing_at = t + 1.0;
        VkSwapchainTimingPropertiesEXT tp = { .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_TIMING_PROPERTIES_EXT };
        if (d->GetSwapchainTimingPropertiesEXT(d->handle, sc->handle, &tp, NULL) == VK_SUCCESS &&
            tp.refreshDuration) {
            float hz = 1e9f / (float)tp.refreshDuration;
            if (fabsf(hz - sc->timing_hz) > 0.5f)
                say("display refresh rate %.2f Hz (present timing)", hz);
            sc->timing_hz = hz;
        }
    }
    return sc->timing_hz;
#else
    (void)sc;
    (void)t;
    return 0.0f;
#endif
}

// multiplier = auto: the fewest frames per rendered one that fill every refresh. FIFO then shows
// them evenly and holds the game at refresh / n. With too few, the display repeats some frames,
// unevenly: judder at a frame rate that looks fine on paper.
// Decided once a second from the window since the last decision. Where the game never waited for
// the display, nothing held it back, so its present rate is its own and n = refresh / rate.
// Where it did, its own rate is hidden: DXVK and vkd3d-proton present from a thread of their
// own, so the time the game spends elsewhere doesn't show. There n - 1 is tried now and then and
// kept if the game still waits for the display; each failed try doubles the wait for the next.
// With a refresh rate set, the display is full when nearly every refresh shows a frame. Without,
// the refresh rate is the rate frames are shown at while the game waits for the display, and
// the display is full when the game waits for it, which a GPU-bound game also does short of
// full (the compositor hands images back only once the GPU is done with them).
// A raise that falls well short of the frames it should show (the rendered rate before it times
// the new multiplier, at most the refresh rate) costs rendered frames for little (the swapchain
// can run short of images to queue its frames in), so it is undone and not repeated for a while.
// Never above `most` (min_fps: a multiplier that would hold the game below it).
static int pace(struct swapchain *sc, double t, float refresh, int most)
{
    struct pacing *p = &sc->pace;
    if (!p->n) {
        p->n = 2;
        p->win_t = t;
        p->down_wait = p->cap_wait = PACE_TRY;
        p->down_at = t + p->down_wait;
    }
    double dt = t - p->win_t;
    if (dt < 1.0) {
        p->win_n++;
        return p->n;
    }
    double waited = __atomic_exchange_n(&p->waited_ns, 0, __ATOMIC_RELAXED) * 1e-9;
    double fps = p->win_n / dt, shown = p->win_shown / dt;
    if (waited > 0.1 * dt && dt < 1.5) {
        p->hz_shown = 0.9 * p->hz_shown + p->win_shown;
        p->hz_t = 0.9 * p->hz_t + dt;
    }
    double hz = refresh > 0 ? refresh : p->hz_t >= 3.0 ? p->hz_shown / p->hz_t : 0.0;
    bool held = refresh > 0 ? shown >= 0.95 * refresh : waited > 0.02 * dt;
    int n = p->n, top = t < p->cap_until ? p->cap : MAX_GEN + 1;
    if (top > most)
        top = most;
    bool judged = !p->settle && dt < 1.5;
    double due = p->up_fps * n;
    if (hz > 0)
        due = fmin(due, hz);
    bool short_of = p->up_fps > 0 && shown < 0.9 * due;
    p->settle = false;
    if (!judged) {
        // n just changed, so the window shows neither, or the game stalled (loading, hidden)
    } else if (short_of && ++p->up_short < 2) {
        // the queue may still be filling after the raise: judge the next window too
    } else if (short_of) {
        say("auto multiplier %dx shows %.1f frames per second of %.1f, back to %dx, not again for %.0f s", n,
            shown, due, p->up_from, p->cap_wait);
        // the game may just have slowed at the same time: a short cap at first, longer
        // when the same raise keeps failing (short of swapchain images)
        p->cap = n - 1;
        n = p->up_from;
        p->cap_until = t + p->cap_wait;
        p->cap_wait = fmin(2.0 * p->cap_wait, PACE_TRY_MAX);
        p->up_fps = 0;
        p->trying = false;
    } else if (held) {
        if (p->trying) {
            say("auto multiplier %dx holds", n);
            p->trying = false;
            p->down_wait = PACE_TRY;
        }
        if (n > 1 && t >= p->down_at) {
            n--;
            p->trying = true;
        }
    } else {
        // a little short of the refresh rate is close enough to fill it
        int want = hz > 0 ? (int)ceil(hz / fps - 0.03) : n + 1;
        if (p->trying) {
            // back to the multiplier that held: the window just tried says little more
            p->trying = false;
            p->down_wait = fmin(2.0 * p->down_wait, PACE_TRY_MAX);
            want = n + 1;
        }
        if (want > n && n < top) {
            p->up_fps = fps;
            p->up_from = n;
            p->up_short = 0;
            n = want < top ? want : top;
        }
    }
    if (n > most)
        n = most;  // min_fps set or raised since
    if (judged && n == p->n && !(short_of && p->up_short < 2)) {
        if (p->up_fps > 0)
            p->cap_wait = PACE_TRY;  // the raise delivered
        p->up_fps = 0;               // the raise was judged (or there was none)
    }
    if (n != p->n) {
        char rate[16] = "unknown";
        if (hz > 0)
            snprintf(rate, sizeof(rate), "%.1f Hz", hz);
        say("auto multiplier %dx%s: %.1f rendered fps, %s display", n, p->trying ? " (trying)" : "", fps, rate);
        p->n = n;
        p->settle = true;
        p->down_at = t + p->down_wait;
    }
    p->win_t = t;
    p->win_n = 1;
    p->win_shown = 0;
    return p->n;
}

// Counts time the game spent waiting for the display, for pace()
static void waited(struct swapchain *sc, double since)
{
    uint64_t ns = (uint64_t)((now_s() - since) * 1e9);
    __atomic_fetch_add(&sc->pace.waited_ns, ns, __ATOMIC_RELAXED);
    __atomic_fetch_add(&sc->floor.waited_ns, ns, __ATOMIC_RELAXED);
}

// Whether gamescope's WSI layer is on in this process: the loader enables it with
// ENABLE_GAMESCOPE_WSI=1 (gamescope sets that) unless DISABLE_GAMESCOPE_WSI=1
static bool gamescope_wsi(void)
{
    const char *on = getenv("ENABLE_GAMESCOPE_WSI"), *off = getenv("DISABLE_GAMESCOPE_WSI");
    return on && !strcmp(on, "1") && !(off && !strcmp(off, "1"));
}

// space: FIFO paces the frames only where the present queue holds them back. Through gamescope's
// WSI layer it doesn't: a real frame and the generated ones before it reach the compositor
// together and the display shows one of them, so the work on the others is lost and the game
// isn't held at refresh / multiplier either. There each present after the first waits until one
// refresh after the one before it, at the display's rate from VK_EXT_present_timing (else
// `refresh`, else 60 Hz). The wait counts as waiting for the display, as FIFO's would, for pace()
// and below_min_fps(). A present that is already late goes out at once and the count starts
// again from it. With `smooth` the presents keep to a grid a refresh apart instead: one that is
// late goes out at once and the next ones catch up, and only a whole refresh behind does the
// grid start again.
static void space_wait(struct swapchain *sc, float cfg_refresh, bool smooth)
{
    if (!sc->space)
        return;
    double t = now_s();
    float hz = display_refresh(sc, t);
    if (!(hz > 20.0f))
        hz = cfg_refresh > 20.0f ? cfg_refresh : 60.0f;
    double period = 1.0 / hz;
    // The grid, but never sooner than 3/4 of a refresh after the last present came back from
    // a call that blocked: it was shown late, and the next one closes the gap from there.
    double grid = sc->space_last + period, target = smooth ? fmax(grid, sc->space_out + 0.75 * period) : grid;
    if (target > t && target - t < 2 * period) {
        double ns = (target - t) * 1e9;
        nanosleep(&(struct timespec){ (time_t)(ns / 1e9), (long)fmod(ns, 1e9) }, NULL);
        sc->space_slept += now_s() - t;
        waited(sc, t);
    }
    sc->space_n++;
    double now = now_s();
    if (smooth)
        sc->space_last = grid > now - period ? fmin(grid, now) : now;
    else
        sc->space_last = target <= now + 0.0005 && target > now - period ? target : now;
}

static VkResult present(struct swapchain *sc, VkQueue queue, const VkPresentInfoKHR *pi)
{
    double t = now_s();
    VkResult r = sc->dev->QueuePresentKHR(queue, pi);
    waited(sc, t);
    sc->pace.win_shown++;
    sc->floor.win_shown++;
    return r;
}

// Waits up to `timeout` ns for the present with this id to reach the screen; VK_TIMEOUT if it hasn't
static VkResult wait_shown(struct swapchain *sc, uint64_t id, bool id2, uint64_t timeout)
{
    struct dev *d = sc->dev;
#ifdef VK_KHR_present_wait2
    if (id2) {
        VkPresentWait2InfoKHR w = { .sType = VK_STRUCTURE_TYPE_PRESENT_WAIT_2_INFO_KHR, .presentId = id, .timeout = timeout };
        return d->WaitForPresent2KHR(d->handle, sc->handle, &w);
    }
#endif
    (void)id2;
    return d->WaitForPresentKHR(d->handle, sc->handle, id, timeout);
}

// The game's own frame. It goes out tagged with a present id (the game's, or the layer's when
// the game gives none) so the layer can see it reach the screen. Generated frames between two
// real ones need the later one rendered, so the game has to be a frame ahead of the display:
// once this frame is queued, the previous one should be on screen. Where it isn't, the game is
// further ahead and its frames wait in the queue, as latency; "latency = low" waits for it
// here, which starts the game's next frame that much later and so that much closer to being
// shown. Otherwise the layer only looks, for the stats.
// A game with VK_KHR_present_wait2 (DXVK 2.7 where the driver has it, as Turnip does) gives its
// ids in VkPresentId2KHR, and they are waited for with vkWaitForPresent2KHR, on a swapchain
// created for it.
static VkResult present_game(struct swapchain *sc, VkQueue queue, const VkPresentInfoKHR *pi, bool low)
{
    struct dev *d = sc->dev;
    if (!d->WaitForPresentKHR && !sc->wait2)
        return present(sc, queue, pi);
    const VkPresentIdKHR *gid = find_struct(pi->pNext, VK_STRUCTURE_TYPE_PRESENT_ID_KHR);
    uint64_t id = gid && gid->swapchainCount && gid->pPresentIds ? gid->pPresentIds[0] : 0;
    bool id2 = false;
#ifdef VK_KHR_present_wait2
    const VkPresentId2KHR *gid2 = sc->wait2 && !id ? find_struct(pi->pNext, VK_STRUCTURE_TYPE_PRESENT_ID_2_KHR) : NULL;
    if (gid2 && gid2->swapchainCount && gid2->pPresentIds && gid2->pPresentIds[0]) {
        id = gid2->pPresentIds[0];
        id2 = true;
    }
#endif
    if (!id2 && !d->WaitForPresentKHR)
        id = 0;  // only the game's present_id2 ids can be followed here
    VkPresentInfoKHR tagged = *pi;
    VkPresentIdKHR mine;
    if (id > sc->present_id) {
        sc->present_id = id;
    } else if (!gid && !d->game_ids && d->WaitForPresentKHR) {  // ids must rise: one of the layer's could match the game's next
        id = ++sc->present_id;
        mine = (VkPresentIdKHR){ VK_STRUCTURE_TYPE_PRESENT_ID_KHR, pi->pNext, 1, &id };
        tagged.pNext = &mine;
    } else {
        id = 0;  // no id from the game for this frame (or out of order): not followed
    }
    VkResult r = present(sc, queue, &tagged);
    if (id && sc->prev_id) {
        sc->lat_n++;
        if (wait_shown(sc, sc->prev_id, sc->prev_id2, 0) == VK_TIMEOUT) {
            sc->lat_behind++;
            if (low) {
                double t = now_s();
                wait_shown(sc, sc->prev_id, sc->prev_id2, LATENCY_TIMEOUT);
                sc->lat_wait += now_s() - t;
                waited(sc, t);
            }
        }
    }
    if (id && r >= 0) {  // a present that failed queued no id to wait for
        sc->prev_id = id;
        sc->prev_id2 = id2;
    }
    return r;
}

// min_fps: below it, a game's frames go out without generated ones between them. Each real
// frame waits for the next one to be rendered before the frames between can be made, so at a
// low rate that wait is long, and the motion between frames is too far to follow well. Judged
// once a second on the rate the game renders at by itself: where FIFO holds it at refresh /
// multiplier (the display full, as pace() tells it), it could go faster and the floor doesn't
// apply (multiplier = auto never holds it below the floor). Off after two windows below, so a
// single hitch doesn't flip it; back on once the rate is a tenth above the floor, so a game
// sitting on it doesn't flip between the two.
static bool below_min_fps(struct swapchain *sc, double t, float min_fps, float refresh)
{
    struct rate_floor *m = &sc->floor;
    if (!(min_fps > 0)) {
        if (m->off)
            say("no minimum frame rate, frame generation back on");
        *m = (struct rate_floor){ 0 };
        return false;
    }
    if (!m->win_t) {
        m->win_t = t;
        __atomic_store_n(&m->waited_ns, 0, __ATOMIC_RELAXED);
    }
    double dt = t - m->win_t;
    if (dt < 1.0) {
        m->win_n++;
        return m->off;
    }
    double waited = __atomic_exchange_n(&m->waited_ns, 0, __ATOMIC_RELAXED) * 1e-9;
    double fps = m->win_n / dt, shown = m->win_shown / dt;
    if (dt < 1.5) {  // longer: the game stalled (loading, hidden), the window says nothing
        bool held = refresh > 0 ? shown >= 0.95 * refresh : waited > 0.02 * dt;
        if (m->off && fps >= 1.1 * min_fps) {
            say("%.1f rendered fps, above min_fps %.0f again: frame generation back on", fps, min_fps);
            m->off = false;
        } else if (!m->off && fps < min_fps && !held) {
            if (++m->below >= 2) {
                say("%.1f rendered fps, below min_fps %.0f: frame generation off", fps, min_fps);
                m->off = true;
            }
        } else {
            m->below = 0;
        }
    }
    m->win_t = t;
    m->win_n = 1;
    m->win_shown = 0;
    return m->off;
}

// ---------- gamescope's frame limit ----------

// Steam's frame limit in its game mode (gamescope) caps every present below the layer, the
// generated frames too, so for auto and min_fps it is the display's rate where it is lower.
// Steam sets it as GAMESCOPE_FPS_LIMIT on the root window of its own Xwayland (:0; games often
// run on another), 0 or absent for none. Read through libxcb, loaded when first needed, so the
// layer needs no X11 to build or run. The protocol structs used are fixed by X11 itself.
typedef struct xcb_connection_t xcb_connection_t;
typedef struct { unsigned int sequence; } xcb_cookie_t;
typedef struct { uint32_t root; } xcb_screen_t;  // only its first field read
typedef struct { xcb_screen_t *data; int rem, index; } xcb_screen_iterator_t;
typedef struct { uint8_t response_type, pad0; uint16_t sequence; uint32_t length, atom; } xcb_intern_atom_reply_t;
typedef struct {
    uint8_t response_type, format;
    uint16_t sequence;
    uint32_t length, type, bytes_after, value_len;
    uint8_t pad0[12];
} xcb_get_property_reply_t;

static struct {
    bool tried;
    void *lib;
    xcb_connection_t *(*connect)(const char *, int *);
    int (*has_error)(xcb_connection_t *);
    void (*disconnect)(xcb_connection_t *);
    const void *(*get_setup)(xcb_connection_t *);
    xcb_screen_iterator_t (*roots)(const void *);
    xcb_cookie_t (*intern_atom)(xcb_connection_t *, uint8_t, uint16_t, const char *);
    xcb_intern_atom_reply_t *(*intern_atom_reply)(xcb_connection_t *, xcb_cookie_t, void **);
    xcb_cookie_t (*get_property)(xcb_connection_t *, uint8_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
    xcb_get_property_reply_t *(*get_property_reply)(xcb_connection_t *, xcb_cookie_t, void **);
    void *(*property_value)(const xcb_get_property_reply_t *);
    int (*property_length)(const xcb_get_property_reply_t *);
    struct xdisp { char name[64]; xcb_connection_t *c; uint32_t root, atom; } disp[2];
    int ndisp;
} xcb;

static bool xcb_load(void)
{
    if (xcb.tried)
        return xcb.lib != NULL;
    xcb.tried = true;
    if (!getenv("GAMESCOPE_WAYLAND_DISPLAY") || !(xcb.lib = dlopen("libxcb.so.1", RTLD_NOW | RTLD_LOCAL)))
        return false;
#define SYM(f, n) (*(void **)&xcb.f = dlsym(xcb.lib, n))
    if (!SYM(connect, "xcb_connect") || !SYM(has_error, "xcb_connection_has_error") ||
        !SYM(disconnect, "xcb_disconnect") || !SYM(get_setup, "xcb_get_setup") ||
        !SYM(roots, "xcb_setup_roots_iterator") || !SYM(intern_atom, "xcb_intern_atom") ||
        !SYM(intern_atom_reply, "xcb_intern_atom_reply") || !SYM(get_property, "xcb_get_property") ||
        !SYM(get_property_reply, "xcb_get_property_reply") || !SYM(property_value, "xcb_get_property_value") ||
        !SYM(property_length, "xcb_get_property_value_length")) {
        dlclose(xcb.lib);
        xcb.lib = NULL;
        return false;
    }
#undef SYM
    const char *own = getenv("DISPLAY");
    if (own && *own)
        snprintf(xcb.disp[xcb.ndisp++].name, sizeof(xcb.disp[0].name), "%s", own);
    if (!own || strcmp(own, ":0"))
        snprintf(xcb.disp[xcb.ndisp++].name, sizeof(xcb.disp[0].name), ":0");
    return true;
}

// The limit on one display: > 0 set, 0 none, -1 not known there (no connection, no such atom yet)
static float xcb_limit(int k)
{
    struct xdisp *x = &xcb.disp[k];
    if (x->c && xcb.has_error(x->c)) {
        xcb.disconnect(x->c);
        x->c = NULL;
    }
    if (!x->c) {
        x->c = xcb.connect(x->name, NULL);
        if (xcb.has_error(x->c)) {
            xcb.disconnect(x->c);
            x->c = NULL;
            return -1;
        }
        x->root = xcb.roots(xcb.get_setup(x->c)).data->root;
        x->atom = 0;
    }
    if (!x->atom) {  // only once it exists: Steam creates it with the first limit
        static const char name[] = "GAMESCOPE_FPS_LIMIT";
        xcb_intern_atom_reply_t *a = xcb.intern_atom_reply(x->c, xcb.intern_atom(x->c, 1, sizeof(name) - 1, name), NULL);
        x->atom = a ? a->atom : 0;
        free(a);
        if (!x->atom)
            return -1;
    }
    xcb_get_property_reply_t *r = xcb.get_property_reply(x->c, xcb.get_property(x->c, 0, x->root, x->atom, 6, 0, 1), NULL);
    float limit = r && r->format == 32 && xcb.property_length(r) >= 4 ? (float)*(uint32_t *)xcb.property_value(r) : -1;
    free(r);
    return limit;
}

static float gamescope_limit(void)
{
    if (!xcb_load())
        return 0;
    for (int k = 0; k < xcb.ndisp; k++) {
        float limit = xcb_limit(k);
        if (limit >= 0)
            return limit;
    }
    return 0;
}

// Replaced in test/pacetest.c
static float (*frame_limit_source)(void) = gamescope_limit;

// Asked at most once a second (the limit changes as the player picks another)
static float frame_limit(double t)
{
    static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
    static double at = -1.0;
    static float limit;
    pthread_mutex_lock(&m);
    if (t >= at || t < at - 1.0) {  // the second: a simulated clock may start over
        at = t + 1.0;
        float l = frame_limit_source();
        if (l != limit) {
            if (l > 0)
                say("frame limit %.0f fps (gamescope): auto fills that, not the display's refresh rate", l);
            else
                say("no frame limit (gamescope) any more");
        }
        limit = l;
    }
    float l = limit;
    pthread_mutex_unlock(&m);
    return l;
}

// Frames shown per rendered one for this present
static int multiplier_now(struct swapchain *sc, double t, const struct config *c)
{
    float hz = 0;
    if (!c->multiplier || c->min_fps > 0) {
        hz = c->refresh > 0 ? c->refresh : display_refresh(sc, t);
        float limit = frame_limit(t);
        if (limit > 0 && (hz <= 0 || limit < hz))
            hz = limit;
    }
    if (below_min_fps(sc, t, c->min_fps, hz))
        return 1;
    if (c->multiplier)
        return c->multiplier;
    int most = MAX_GEN + 1;
    // without a known refresh rate, the one pace() measures
    float shown_hz = hz > 0 ? hz : sc->pace.hz_t >= 3.0 ? sc->pace.hz_shown / sc->pace.hz_t : 0;
    if (c->min_fps > 0 && shown_hz > 0 && shown_hz / c->min_fps < most)
        most = shown_hz / c->min_fps < 1 ? 1 : (int)(shown_hz / c->min_fps);
    return pace(sc, t, hz, most);
}

static void present_image(struct swapchain *sc, VkQueue queue, uint32_t image, VkSemaphore wait)
{
    VkPresentInfoKHR pi = {
        .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &wait,
        .swapchainCount = 1,
        .pSwapchains = &sc->handle,
        .pImageIndices = &image,
    };
    present(sc, queue, &pi);
}

static VkResult present_frames(VkQueue queue, const VkPresentInfoKHR *pi, struct swapchain *sc)
{
    struct dev *d = find_dev(KEY(queue));
    if (!sc || (sc->broken && now_s() < sc->retry_at))
        return d->QueuePresentKHR(queue, pi);
    VkDevice dev = d->handle;
    struct config c = config_get();
    int mult = multiplier_now(sc, now_s(), &c);
    status_write(mult);
    if (sc->rec)
        rec_poll(sc, false);
    uint32_t family = queue_family(d, queue);
    if (mult < 2 || family >= d->nfamilies || !(d->families[family].queueFlags & VK_QUEUE_COMPUTE_BIT)) {
        if (sc->rec)
            rec_stop(sc, "frame generation went off");
        sc->have_prev = sc->have_mv = false;
        return present_game(sc, queue, pi, c.low_latency);
    }
    if (sc->ring_built && sc->family != family) {
        // presented from another queue family now (rare): start over there
        sc_free(sc);
    }
    bool ok = sc->ring_built || ring_build(sc, family);
    if (ok && sc->flow_built && sc->flow_scale != c.flow_scale)
        flow_free(sc);
    ok = ok && (sc->flow_built || flow_build(sc, c.flow_scale));
    if (!ok) {
        sc->retry_wait = sc->retry_wait ? fmin(2.0 * sc->retry_wait, 300.0) : 10.0;
        say("couldn't create its resources, frame generation off for this swapchain (trying again in %.0f s)",
            sc->retry_wait);
        sc_free(sc);
        sc->broken = true;
        sc->retry_at = now_s() + sc->retry_wait;
        return present_game(sc, queue, pi, c.low_latency);
    }
    if (sc->broken) {
        say("created its resources now, frame generation back on");
        sc->broken = false;
        sc->retry_wait = 0.0;
    }

    int slot = sc->count % RING;
    struct frame *f = &sc->frames[slot];
    if (f->pending) {
        d->WaitForFences(dev, 1, &f->fence, VK_TRUE, UINT64_MAX);
        f->pending = false;
        if (c.stats)
            stats(sc, slot, mult, c.low_latency);
    }

    // Allocated before any image is acquired, so failing here leaves nothing to hand back
    uint32_t nwait_max = pi->waitSemaphoreCount + MAX_GEN;
    VkSemaphore *waits = malloc(nwait_max * sizeof(*waits));
    VkPipelineStageFlags *stages = malloc(nwait_max * sizeof(*stages));
    if (!waits || !stages) {
        free(waits);
        free(stages);
        sc->have_prev = sc->have_mv = false;
        return present_game(sc, queue, pi, c.low_latency);
    }
    d->ResetFences(dev, 1, &f->fence);

    // Spare images for the generated frames. Waiting here is FIFO pacing at work; a timeout
    // means the images ran out (preserve_images) or presentation stalled (hidden window, as
    // while Steam's menu is open in gamescope). The try for one more waits for an image too:
    // with the display full, FIFO frees none until the next refresh, so a try that doesn't wait
    // never finds one. A failed try stalls the game for PROBE_TIMEOUT, so the wait before the
    // next one doubles, and a swapchain that is really short of images stalls only now and then.
    uint32_t idx = pi->pImageIndices[0], acq[MAX_GEN], ngen = 0;
    while (sc->have_prev && ngen < (uint32_t)mult - 1) {
        bool probe = ngen >= sc->gen_limit;
        if (probe && now_s() < sc->probe_at)
            break;
        double t = now_s();
        VkResult r = d->AcquireNextImageKHR(dev, sc->handle, probe ? PROBE_TIMEOUT : ACQUIRE_TIMEOUT, f->acquired[ngen],
                                            VK_NULL_HANDLE, &acq[ngen]);
        waited(sc, t);
        if (r == VK_TIMEOUT || r == VK_NOT_READY) {
            if (!probe) {
                sc->gen_limit = ngen;
                sc->probe_wait = PROBE_WAIT;
            } else {
                sc->probe_wait = fmin(2.0 * sc->probe_wait, PROBE_WAIT_MAX);
            }
            say("no spare swapchain image after %u generated frames, generating at most that many, "
                "trying again in %.0f s", ngen, sc->probe_wait);
            sc->probe_at = now_s() + sc->probe_wait;
            break;
        }
        if (r != VK_SUCCESS && r != VK_SUBOPTIMAL_KHR)
            break;
        if (probe) {
            say("found a spare swapchain image again, generating up to %u frames", ngen + 1);
            sc->gen_limit = ngen + 1;
        }
        ngen++;
    }

    if (c.record > 0 && c.burst <= 0 && c.dump[0] && c.dump_serial != sc->dump_serial) {
        sc->dump_serial = c.dump_serial;
        if (sc->rec)
            say("recording to %s: the last recording is still being written", c.dump);
        else
            rec_start(sc, &c);
    }
    uint32_t rec_at = sc->rec ? sc->rec->used : 0;  // its first frame this present, if it records any
    bool fresh = sc->fresh;
    record(sc, f->cmd, slot, idx, acq, ngen, c.flow);
    bool rec = sc->rec && sc->rec->used > rec_at;

    // The game's wait semaphores gate our copy of its frame; its present then waits for us.
    uint32_t nwait = pi->waitSemaphoreCount + ngen;
    for (uint32_t i = 0; i < pi->waitSemaphoreCount; i++)
        waits[i] = pi->pWaitSemaphores[i];
    for (uint32_t k = 0; k < ngen; k++)
        waits[pi->waitSemaphoreCount + k] = f->acquired[k];
    for (uint32_t i = 0; i < nwait; i++)
        stages[i] = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSemaphore signals[MAX_GEN + 1];
    for (uint32_t k = 0; k < ngen; k++)
        signals[k] = sc->present_sems[acq[k]];
    signals[ngen] = sc->present_sems[idx];
    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = nwait,
        .pWaitSemaphores = waits,
        .pWaitDstStageMask = stages,
        .commandBufferCount = 1,
        .pCommandBuffers = &f->cmd,
        .signalSemaphoreCount = ngen + 1,
        .pSignalSemaphores = signals,
    };
    VkResult r = d->QueueSubmit(queue, 1, &si, f->fence);
    free(waits);
    free(stages);
    if (r != VK_SUCCESS) {
        // A failed submit leaves its semaphores as they were. Hand the acquired images back
        // (their presents consume the acquire semaphores; they show stale contents) and present
        // the game's frame as it asked, or the swapchain runs out of images.
        sc->fresh = fresh;  // its layout transitions didn't run
        if (rec) {
            sc->rec->used = rec_at;
            sc->rec->first[slot] = UINT32_MAX;
        }
        sc->have_prev = sc->have_mv = false;
        for (uint32_t k = 0; k < ngen; k++)
            present_image(sc, queue, acq[k], f->acquired[k]);
        return present_game(sc, queue, pi, c.low_latency);
    }
    f->pending = true;
    if (ngen && getenv("KETTLE_FG_DUMP")) {
        const char *at = getenv("KETTLE_FG_DUMP_FRAME");
        if (sc->count == (uint64_t)(at ? atoll(at) : 300))
            dump(sc, f, queue, ngen, getenv("KETTLE_FG_DUMP"));
    }
    if (ngen && c.dump[0] && c.dump_serial != sc->dump_serial) {
        sc->dump_serial = c.dump_serial;
        if (c.burst > 0) {
            if (!sc->burst.n)
                burst_start(sc, c.burst, c.dump);
        } else {
            dump(sc, f, queue, ngen, c.dump);
        }
    }
    if (sc->burst.n)
        burst_capture(sc, queue);

    // smooth: spaced presents reach gamescope when the GPU has drawn them, not when they are made. All
    // of this present's frames come from the one submit above (the end of the game's frame and
    // the layer's work, 10 ms of it in Skyrim at 1080p with the camera turning), so they wait
    // for it first: else the generated frame arrived 8 ms late and the real one right after it.
    // A spaced present can also block (gamescope's WSI layer held a generated frame ~10 ms):
    // space_wait() then keeps the next one 3/4 of a refresh from when it came back. Counting a
    // whole refresh from there let every late present push the rest back, so the game ran under
    // 30 fps. Even so it costs power where the GPU is short of time: the wait loses the overlap
    // of the layer's work with the game's next frame, and a frame late on an even beat is a
    // hitch to Auto TDP, so it keeps a higher GPU clock (Skyrim at 1080p, camera turning:
    // 5.5 W, even; without, 4.4 W with frames 12/21 ms apart). Hence a choice, off by default.
    if (ngen && sc->space && c.smooth) {
        double t = now_s();
        d->WaitForFences(dev, 1, &f->fence, VK_TRUE, UINT64_MAX);
        waited(sc, t);
    }
    for (uint32_t k = 0; k < ngen; k++) {
        space_wait(sc, c.refresh, c.smooth);
        present_image(sc, queue, acq[k], sc->present_sems[acq[k]]);
        if (sc->space)
            sc->space_out = now_s();
        if (rec)
            sc->rec->frames[rec_at + k].t = now_s() - sc->rec->t0;
    }
    VkPresentInfoKHR real = *pi;
    real.waitSemaphoreCount = 1;
    real.pWaitSemaphores = &sc->present_sems[idx];
    if (ngen)
        space_wait(sc, c.refresh, c.smooth);
    r = present_game(sc, queue, &real, c.low_latency);
    if (sc->space)
        sc->space_out = ngen ? now_s() : (sc->space_last = now_s());
    if (rec)
        sc->rec->frames[rec_at + ngen].t = now_s() - sc->rec->t0;

    sc->shown += ngen + 1;
    sc->count++;
    sc->cur ^= 1;
    sc->have_prev = true;
    sc->have_mv = ngen && c.flow;
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL QueuePresentKHR(VkQueue queue, const VkPresentInfoKHR *pi)
{
    static const VkPresentModeKHR fifo = VK_PRESENT_MODE_FIFO_KHR;
    struct dev *d = find_dev(KEY(queue));
    struct swapchain *sc = pi->swapchainCount == 1 ? find_sc(d, pi->pSwapchains[0], false) : NULL;
    // A present naming several swapchains (rare) goes out as it is, without its frames in the
    // history: the next frame of each starts it again rather than following one from before
    for (uint32_t k = 0; pi->swapchainCount > 1 && k < pi->swapchainCount; k++) {
        struct swapchain *other = find_sc(d, pi->pSwapchains[k], false);
        if (other)
            other->have_prev = other->have_mv = false;
    }
    // A swapchain created with a list of present modes (VK_EXT_swapchain_maintenance1, as DXVK
    // and vkd3d-proton do) takes a mode with each present, and keeps it for presents that name
    // none, the layer's own included. Outside FIFO they replace each other instead of queuing,
    // and generated frames never reach the screen. The game's struct is pointed at FIFO for the
    // call, then restored.
    VkSwapchainPresentModeInfoEXT *pm =
        sc && sc->fifo ? (void *)find_struct(pi->pNext, VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODE_INFO_EXT) : NULL;
    if (!pm || pm->pPresentModes[0] == fifo)
        return present_frames(queue, pi, sc);
    if (!sc->mode_said) {
        say("game presents with present mode %d, made FIFO (fifo = true)", pm->pPresentModes[0]);
        sc->mode_said = true;
    }
    const VkPresentModeKHR *asked = pm->pPresentModes;
    pm->pPresentModes = &fifo;
    VkResult r = present_frames(queue, pi, sc);
    pm->pPresentModes = asked;
    return r;
}

// ---------- swapchains ----------

// Swapchain formats handled, as the history format their raw bits are copied into
static VkFormat hist_format(VkFormat f, bool *bgr)
{
    *bgr = false;
    switch (f) {
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
        *bgr = true;
        return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        *bgr = true;
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    default:
        return VK_FORMAT_UNDEFINED;
    }
}

#ifdef VK_EXT_present_timing
// The device having VK_EXT_present_timing doesn't mean every surface does (X11, say)
static bool surface_timing(struct dev *d, VkSurfaceKHR surface)
{
    if (!d->inst->GetPhysicalDeviceSurfaceCapabilities2KHR)
        return false;
    VkPresentTimingSurfaceCapabilitiesEXT pt = { .sType = VK_STRUCTURE_TYPE_PRESENT_TIMING_SURFACE_CAPABILITIES_EXT };
    VkSurfaceCapabilities2KHR caps = { .sType = VK_STRUCTURE_TYPE_SURFACE_CAPABILITIES_2_KHR, .pNext = &pt };
    VkPhysicalDeviceSurfaceInfo2KHR si = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SURFACE_INFO_2_KHR,
                                           .surface = surface };
    return d->inst->GetPhysicalDeviceSurfaceCapabilities2KHR(d->phys, &si, &caps) == VK_SUCCESS &&
           pt.presentTimingSupported;
}
#endif

static VKAPI_ATTR VkResult VKAPI_CALL CreateSwapchainKHR(VkDevice device, const VkSwapchainCreateInfoKHR *ci,
                                                         const VkAllocationCallbacks *alloc, VkSwapchainKHR *out)
{
    struct dev *d = find_dev(KEY(device));
    struct config c = config_get();
    const VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkSurfaceCapabilitiesKHR caps;
    bool bgr;
    VkFormat hist = hist_format(ci->imageFormat, &bgr);
    const char *why = NULL;
    if (hist == VK_FORMAT_UNDEFINED)
        why = "unsupported format";
    else if (ci->imageArrayLayers != 1)
        why = "layered images";
    else if (!d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR ||
             d->inst->GetPhysicalDeviceSurfaceCapabilitiesKHR(d->phys, ci->surface, &caps) != VK_SUCCESS)
        why = "no surface capabilities";
    else if ((caps.supportedUsageFlags & usage) != usage)
        why = "surface lacks transfer usage";
    if (why) {
        say("swapchain %ux%u format %d: %s, frame generation off", ci->imageExtent.width, ci->imageExtent.height,
            ci->imageFormat, why);
        return d->CreateSwapchainKHR(device, ci, alloc, out);
    }

    VkSwapchainCreateInfoKHR ci2 = *ci;
    ci2.imageUsage |= usage;
    uint32_t extra = 0;
    if (!c.preserve_images) {
        ci2.minImageCount += MAX_GEN;
        if (caps.maxImageCount && ci2.minImageCount > caps.maxImageCount)
            ci2.minImageCount = caps.maxImageCount;
        extra = ci2.minImageCount - ci->minImageCount;
    }
    // generated frames are queued back to back; any mode that replaces queued frames drops them.
    // A list of modes to switch between per present (see QueuePresentKHR) becomes FIFO alone
    // for the call; the game's struct is restored after.
    static const VkPresentModeKHR fifo = VK_PRESENT_MODE_FIFO_KHR;
    VkSwapchainPresentModesCreateInfoEXT *modes =
        c.fifo ? (void *)find_struct(ci->pNext, VK_STRUCTURE_TYPE_SWAPCHAIN_PRESENT_MODES_CREATE_INFO_EXT) : NULL;
    uint32_t nmodes = modes ? modes->presentModeCount : 0;
    const VkPresentModeKHR *asked = modes ? modes->pPresentModes : NULL;
    if (c.fifo)
        ci2.presentMode = VK_PRESENT_MODE_FIFO_KHR;
    if (modes) {
        modes->presentModeCount = 1;
        modes->pPresentModes = &fifo;
    }
    bool timing = false;
#ifdef VK_EXT_present_timing
    if (d->GetSwapchainTimingPropertiesEXT && surface_timing(d, ci->surface)) {
        ci2.flags |= VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;  // for the refresh rate
        timing = true;
    }
#endif
    VkResult r = d->CreateSwapchainKHR(device, &ci2, alloc, out);
#ifdef VK_EXT_present_timing
    // as the game asked, then; not after a failure has retired the old swapchain, which the
    // retry couldn't name again
    if (r != VK_SUCCESS && timing && !ci2.oldSwapchain) {
        ci2.flags &= ~VK_SWAPCHAIN_CREATE_PRESENT_TIMING_BIT_EXT;
        timing = false;
        r = d->CreateSwapchainKHR(device, &ci2, alloc, out);
    }
#endif
    if (modes) {
        modes->presentModeCount = nmodes;
        modes->pPresentModes = asked;
    }
    if (r != VK_SUCCESS)
        return r;

    struct swapchain *sc = calloc(1, sizeof(*sc));
    if (sc && d->GetSwapchainImagesKHR(device, *out, &sc->nimages, NULL) == VK_SUCCESS &&
        (sc->images = calloc(sc->nimages, sizeof(VkImage))) &&
        (sc->present_sems = calloc(sc->nimages, sizeof(VkSemaphore))) &&
        d->GetSwapchainImagesKHR(device, *out, &sc->nimages, sc->images) == VK_SUCCESS) {
        sc->handle = *out;
        sc->dev = d;
        sc->extent = ci->imageExtent;
        sc->hist_format = hist;
        sc->gen_limit = MAX_GEN;
        sc->dump_serial = c.dump_serial;  // only requests made after it exists
        sc->bgr = bgr;
        sc->fifo = c.fifo;
        sc->timing = timing;
        sc->space = c.space > 0 || (c.space < 0 && c.fifo && gamescope_wsi());
#ifdef VK_KHR_present_wait2
        sc->wait2 = (ci->flags & VK_SWAPCHAIN_CREATE_PRESENT_WAIT_2_BIT_KHR) && d->WaitForPresent2KHR;
#endif
        // a recreated swapchain (resize, mode change) keeps what auto pacing has learned, and
        // whether the game was below min_fps
        struct swapchain *old = ci->oldSwapchain ? find_sc(d, ci->oldSwapchain, false) : NULL;
        if (old && old->pace.n) {
            sc->pace = old->pace;
            sc->pace.waited_ns = 0;
            sc->pace.settle = true;
        }
        if (old)
            sc->floor = (struct rate_floor){ .off = old->floor.off };
        pthread_mutex_lock(&lock);
        sc->next = swapchains;
        swapchains = sc;
        pthread_mutex_unlock(&lock);
        say("swapchain %ux%u format %d, %u images (%u extra), present mode %d%s%s", ci->imageExtent.width,
            ci->imageExtent.height, ci->imageFormat, sc->nimages, extra, ci2.presentMode,
            modes ? " (the game's choice of modes per present taken away)" : "",
            sc->space ? ", presents spaced a refresh apart (space)" : "");
    } else if (sc) {
        free(sc->images);
        free(sc->present_sems);
        free(sc);
    }
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL DestroySwapchainKHR(VkDevice device, VkSwapchainKHR swapchain,
                                                      const VkAllocationCallbacks *alloc)
{
    struct dev *d = find_dev(KEY(device));
    struct swapchain *sc = swapchain ? find_sc(d, swapchain, true) : NULL;
    if (sc)
        sc_destroy(sc);
    d->DestroySwapchainKHR(device, swapchain, alloc);
}

// The game's own acquires: where it waits for the display when the layer generates nothing
static VKAPI_ATTR VkResult VKAPI_CALL AcquireNextImageKHR(VkDevice device, VkSwapchainKHR swapchain, uint64_t timeout,
                                                          VkSemaphore semaphore, VkFence fence, uint32_t *index)
{
    struct dev *d = find_dev(KEY(device));
    struct swapchain *sc = find_sc(d, swapchain, false);
    double t = now_s();
    VkResult r = d->AcquireNextImageKHR(device, swapchain, timeout, semaphore, fence, index);
    if (sc)
        waited(sc, t);
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL AcquireNextImage2KHR(VkDevice device, const VkAcquireNextImageInfoKHR *ai,
                                                           uint32_t *index)
{
    struct dev *d = find_dev(KEY(device));
    struct swapchain *sc = find_sc(d, ai->swapchain, false);
    double t = now_s();
    VkResult r = d->AcquireNextImage2KHR(device, ai, index);
    if (sc)
        waited(sc, t);
    return r;
}

// ---------- instance, device, queues ----------

static VKAPI_ATTR VkResult VKAPI_CALL CreateInstance(const VkInstanceCreateInfo *ci,
                                                     const VkAllocationCallbacks *alloc, VkInstance *out)
{
    VkLayerInstanceCreateInfo *link = (VkLayerInstanceCreateInfo *)ci->pNext;
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO &&
                     link->function == VK_LAYER_LINK_INFO))
        link = (VkLayerInstanceCreateInfo *)link->pNext;
    if (!link)
        return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    // Each layer below moves the same link on, so a second try down the chain starts it here again
    VkLayerInstanceLink *below = link->u.pLayerInfo;

    PFN_vkCreateInstance create = (PFN_vkCreateInstance)gipa(NULL, "vkCreateInstance");
    // VK_EXT_present_timing (the display's refresh rate, for multiplier = auto) needs
    // VK_KHR_get_surface_capabilities2 on the instance: added where the game didn't, and left
    // out again if the instance can't have it
    bool caps2 = false;
    for (uint32_t k = 0; k < ci->enabledExtensionCount; k++)
        caps2 |= !strcmp(ci->ppEnabledExtensionNames[k], VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
    VkResult r = VK_ERROR_EXTENSION_NOT_PRESENT;
    const char **names = caps2 ? NULL : calloc(ci->enabledExtensionCount + 1, sizeof(*names));
    if (names) {
        VkInstanceCreateInfo ci2 = *ci;
        memcpy(names, ci->ppEnabledExtensionNames, ci->enabledExtensionCount * sizeof(*names));
        names[ci->enabledExtensionCount] = VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME;
        ci2.enabledExtensionCount++;
        ci2.ppEnabledExtensionNames = names;
        r = create(&ci2, alloc, out);
        free(names);
        caps2 = r == VK_SUCCESS;
    }
    if (!caps2 || !names) {
        link->u.pLayerInfo = below;
        r = create(ci, alloc, out);
    }
    if (r != VK_SUCCESS)
        return r;

    struct inst *i = calloc(1, sizeof(*i));
    if (!i) {
        ((PFN_vkDestroyInstance)gipa(*out, "vkDestroyInstance"))(*out, alloc);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    i->key = KEY(*out);
    i->handle = *out;
    i->gipa = gipa;
    i->surface_caps2 = caps2;
#define LOAD(n) i->n = (PFN_vk##n)gipa(*out, "vk" #n)
    LOAD(DestroyInstance);
    LOAD(GetPhysicalDeviceQueueFamilyProperties);
    LOAD(GetPhysicalDeviceMemoryProperties);
    LOAD(GetPhysicalDeviceProperties);
    LOAD(GetPhysicalDeviceSurfaceCapabilitiesKHR);
    LOAD(EnumerateDeviceExtensionProperties);
    LOAD(GetPhysicalDeviceFeatures2);
    if (caps2)
        LOAD(GetPhysicalDeviceSurfaceCapabilities2KHR);
    if (!i->GetPhysicalDeviceFeatures2)
        i->GetPhysicalDeviceFeatures2 = (PFN_vkGetPhysicalDeviceFeatures2)gipa(*out, "vkGetPhysicalDeviceFeatures2KHR");
#undef LOAD
    pthread_mutex_lock(&lock);
    i->next = insts;
    insts = i;
    pthread_mutex_unlock(&lock);
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL DestroyInstance(VkInstance instance, const VkAllocationCallbacks *alloc)
{
    if (!instance)
        return;
    struct inst *i = unlink_key((void **)&insts, KEY(instance));
    if (i) {
        i->DestroyInstance(instance, alloc);
        free(i);
    }
}

// Latency: VK_KHR_present_wait lets the layer see when the game's frames reach the screen
// ("latency = low" holds the game until its previous one is shown). Where the device has it
// (and VK_KHR_present_id, which it needs), it is enabled on the game's device, unless the game
// turned either off. Returns the extension list to create the device with, or NULL to leave
// the game's create info alone; ci2 and the feature structs are filled in to go with it.
// With them, where the device and instance allow, VK_EXT_present_timing (and VK_KHR_present_id2
// and VK_KHR_calibrated_timestamps, which it needs): it tells the display's refresh rate, for
// multiplier = auto. *timing says whether it was added.
struct device_extras {
    VkPhysicalDevicePresentIdFeaturesKHR id;
    VkPhysicalDevicePresentWaitFeaturesKHR wait;
#ifdef VK_EXT_present_timing
    VkPhysicalDevicePresentId2FeaturesKHR id2;
    VkPhysicalDevicePresentTimingFeaturesEXT timing;
#endif
};

static bool has_ext(const VkExtensionProperties *ext, uint32_t n, const char *name)
{
    for (uint32_t k = 0; k < n; k++)
        if (!strcmp(ext[k].extensionName, name))
            return true;
    return false;
}

static bool names_ext(const char *const *names, uint32_t n, const char *name)
{
    for (uint32_t k = 0; k < n; k++)
        if (!strcmp(names[k], name))
            return true;
    return false;
}

static const char **present_wait_enable(struct inst *i, VkPhysicalDevice phys, const VkDeviceCreateInfo *ci,
                                         VkDeviceCreateInfo *ci2, struct device_extras *x, bool *timing)
{
    *timing = false;
    if (!i->EnumerateDeviceExtensionProperties || !i->GetPhysicalDeviceFeatures2)
        return NULL;
    const char *const *app = ci->ppEnabledExtensionNames;
    bool app_swapchain = names_ext(app, ci->enabledExtensionCount, VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    bool app_id = names_ext(app, ci->enabledExtensionCount, VK_KHR_PRESENT_ID_EXTENSION_NAME);
    bool app_wait = names_ext(app, ci->enabledExtensionCount, VK_KHR_PRESENT_WAIT_EXTENSION_NAME);
    const VkPhysicalDevicePresentIdFeaturesKHR *gid =
        find_struct(ci->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR);
    const VkPhysicalDevicePresentWaitFeaturesKHR *gw =
        find_struct(ci->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR);
    if (!app_swapchain || (gid && !gid->presentId) || (gw && !gw->presentWait))
        return NULL;

    uint32_t n = 0;
    VkExtensionProperties *ext = NULL;
    if (i->EnumerateDeviceExtensionProperties(phys, NULL, &n, NULL) != VK_SUCCESS || !n ||
        !(ext = calloc(n, sizeof(*ext))) || i->EnumerateDeviceExtensionProperties(phys, NULL, &n, ext) < 0) {
        free(ext);
        return NULL;
    }
    bool has_id = has_ext(ext, n, VK_KHR_PRESENT_ID_EXTENSION_NAME);
    bool has_wait = has_ext(ext, n, VK_KHR_PRESENT_WAIT_EXTENSION_NAME);
#ifdef VK_EXT_present_timing
    bool has_timing = i->surface_caps2 && has_ext(ext, n, VK_EXT_PRESENT_TIMING_EXTENSION_NAME) &&
                      has_ext(ext, n, VK_KHR_PRESENT_ID_2_EXTENSION_NAME) &&
                      has_ext(ext, n, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME);
    // the game's own say on them: none, or on
    const VkPhysicalDevicePresentId2FeaturesKHR *gid2 =
        find_struct(ci->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR);
    const VkPhysicalDevicePresentTimingFeaturesEXT *gt =
        find_struct(ci->pNext, VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT);
    has_timing = has_timing && !(gid2 && !gid2->presentId2) && !(gt && !gt->presentTiming);
    VkPhysicalDevicePresentTimingFeaturesEXT qt = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT };
    VkPhysicalDevicePresentId2FeaturesKHR qi2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR,
                                                  .pNext = &qt };
#endif
    free(ext);
    VkPhysicalDevicePresentWaitFeaturesKHR qw = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR };
    VkPhysicalDevicePresentIdFeaturesKHR qi = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR,
                                                .pNext = &qw };
    VkPhysicalDeviceFeatures2 f2 = { .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &qi };
#ifdef VK_EXT_present_timing
    if (has_timing)
        qw.pNext = &qi2;
#endif
    if (!has_id || !has_wait)
        return NULL;
    i->GetPhysicalDeviceFeatures2(phys, &f2);
    if (!qi.presentId || !qw.presentWait)
        return NULL;
#ifdef VK_EXT_present_timing
    *timing = has_timing && qi2.presentId2 && qt.presentTiming;
#endif

    const char **names = calloc(ci->enabledExtensionCount + 5, sizeof(*names));
    if (!names)
        return NULL;
    uint32_t count = 0;
    for (uint32_t k = 0; k < ci->enabledExtensionCount; k++)
        names[count++] = ci->ppEnabledExtensionNames[k];
    if (!app_id)
        names[count++] = VK_KHR_PRESENT_ID_EXTENSION_NAME;
    if (!app_wait)
        names[count++] = VK_KHR_PRESENT_WAIT_EXTENSION_NAME;
    *ci2 = *ci;
    // a game that names the extensions without their features gets them on (it didn't say off)
    if (!gid) {
        x->id = (VkPhysicalDevicePresentIdFeaturesKHR){ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_FEATURES_KHR,
                                                        (void *)ci2->pNext, VK_TRUE };
        ci2->pNext = &x->id;
    }
    if (!gw) {
        x->wait = (VkPhysicalDevicePresentWaitFeaturesKHR){ VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_WAIT_FEATURES_KHR,
                                                            (void *)ci2->pNext, VK_TRUE };
        ci2->pNext = &x->wait;
    }
#ifdef VK_EXT_present_timing
    if (*timing) {
        const char *more[] = { VK_KHR_PRESENT_ID_2_EXTENSION_NAME, VK_KHR_CALIBRATED_TIMESTAMPS_EXTENSION_NAME,
                               VK_EXT_PRESENT_TIMING_EXTENSION_NAME };
        for (int k = 0; k < 3; k++)
            if (!names_ext(names, count, more[k]))
                names[count++] = more[k];
        if (!gid2) {
            x->id2 = (VkPhysicalDevicePresentId2FeaturesKHR){
                VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_ID_2_FEATURES_KHR, (void *)ci2->pNext, VK_TRUE };
            ci2->pNext = &x->id2;
        }
        if (!gt) {
            x->timing = (VkPhysicalDevicePresentTimingFeaturesEXT){
                .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PRESENT_TIMING_FEATURES_EXT,
                .pNext = (void *)ci2->pNext,
                .presentTiming = VK_TRUE,
            };
            ci2->pNext = &x->timing;
        }
    }
#endif
    ci2->enabledExtensionCount = count;
    ci2->ppEnabledExtensionNames = names;
    return names;
}

static VKAPI_ATTR VkResult VKAPI_CALL CreateDevice(VkPhysicalDevice phys, const VkDeviceCreateInfo *ci,
                                                   const VkAllocationCallbacks *alloc, VkDevice *out)
{
    VkLayerDeviceCreateInfo *link = (VkLayerDeviceCreateInfo *)ci->pNext, *cb = link;
    while (link && !(link->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                     link->function == VK_LAYER_LINK_INFO))
        link = (VkLayerDeviceCreateInfo *)link->pNext;
    while (cb && !(cb->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO &&
                   cb->function == VK_LOADER_DATA_CALLBACK))
        cb = (VkLayerDeviceCreateInfo *)cb->pNext;
    struct inst *i = find_inst(KEY(phys));
    if (!link || !cb || !i)
        return VK_ERROR_INITIALIZATION_FAILED;
    PFN_vkGetInstanceProcAddr gipa = link->u.pLayerInfo->pfnNextGetInstanceProcAddr;
    PFN_vkGetDeviceProcAddr gdpa = link->u.pLayerInfo->pfnNextGetDeviceProcAddr;
    link->u.pLayerInfo = link->u.pLayerInfo->pNext;
    VkLayerDeviceLink *below = link->u.pLayerInfo;  // as in CreateInstance

    PFN_vkCreateDevice create = (PFN_vkCreateDevice)gipa(i->handle, "vkCreateDevice");
    VkDeviceCreateInfo ci2;
    struct device_extras extras;
    bool timing;
    const char **names = present_wait_enable(i, phys, ci, &ci2, &extras, &timing);
    VkResult r = VK_ERROR_INITIALIZATION_FAILED;
    if (names)
        r = create(phys, &ci2, alloc, out);
    free(names);
    bool present_wait = names && r == VK_SUCCESS;
    timing = timing && present_wait;
    if (!present_wait) {  // without them (or as the game asked, when adding them failed)
        link->u.pLayerInfo = below;
        r = create(phys, ci, alloc, out);
    }
    if (r != VK_SUCCESS)
        return r;

    struct dev *d = calloc(1, sizeof(*d));
    if (d) {
        i->GetPhysicalDeviceQueueFamilyProperties(phys, &d->nfamilies, NULL);
        d->families = calloc(d->nfamilies ? d->nfamilies : 1, sizeof(*d->families));
    }
    if (!d || !d->families) {
        ((PFN_vkDestroyDevice)gdpa(*out, "vkDestroyDevice"))(*out, alloc);
        free(d);
        return VK_ERROR_OUT_OF_HOST_MEMORY;
    }
    i->GetPhysicalDeviceQueueFamilyProperties(phys, &d->nfamilies, d->families);
    i->GetPhysicalDeviceMemoryProperties(phys, &d->mem);
    VkPhysicalDeviceProperties props;
    i->GetPhysicalDeviceProperties(phys, &props);
    d->ts_period = props.limits.timestampPeriod;
    d->atom = props.limits.nonCoherentAtomSize ? props.limits.nonCoherentAtomSize : 1;
    d->wide_x = wide_group_x(&props.limits);
    d->key = KEY(*out);
    d->handle = *out;
    d->phys = phys;
    d->inst = i;
    d->gdpa = gdpa;
    d->set_loader_data = cb->u.pfnSetDeviceLoaderData;
    d->game_ids = names_ext(ci->ppEnabledExtensionNames, ci->enabledExtensionCount, VK_KHR_PRESENT_ID_EXTENSION_NAME);
#ifdef VK_KHR_present_id2
    d->game_ids |= names_ext(ci->ppEnabledExtensionNames, ci->enabledExtensionCount, VK_KHR_PRESENT_ID_2_EXTENSION_NAME);
#endif
#define X(n) d->n = (PFN_vk##n)gdpa(*out, "vk" #n);
    DEV_FUNCS(X)
#undef X
    if (present_wait)
        d->WaitForPresentKHR = (PFN_vkWaitForPresentKHR)gdpa(*out, "vkWaitForPresentKHR");
#ifdef VK_KHR_present_wait2
    if (names_ext(ci->ppEnabledExtensionNames, ci->enabledExtensionCount, VK_KHR_PRESENT_WAIT_2_EXTENSION_NAME))
        d->WaitForPresent2KHR = (PFN_vkWaitForPresent2KHR)gdpa(*out, "vkWaitForPresent2KHR");
#endif
#ifdef VK_EXT_present_timing
    if (timing)
        d->GetSwapchainTimingPropertiesEXT =
            (PFN_vkGetSwapchainTimingPropertiesEXT)gdpa(*out, "vkGetSwapchainTimingPropertiesEXT");
#endif
    pthread_mutex_lock(&lock);
    d->next = devs;
    devs = d;
    pthread_mutex_unlock(&lock);
    bool wait2 = false;
#ifdef VK_KHR_present_wait2
    wait2 = d->WaitForPresent2KHR;
#endif
    say("on %s%s%s%s", props.deviceName, d->WaitForPresentKHR || wait2 ? "" : ", no present wait (latency = low off)",
        wait2 ? ", the game's present wait 2" : "",
#ifdef VK_EXT_present_timing
        d->GetSwapchainTimingPropertiesEXT ? ", present timing (refresh rate from the display)" :
#endif
        "");
    return VK_SUCCESS;
}

static VKAPI_ATTR void VKAPI_CALL DestroyDevice(VkDevice device, const VkAllocationCallbacks *alloc)
{
    if (!device)
        return;
    struct dev *d = unlink_key((void **)&devs, KEY(device));
    if (!d)
        return;
    // swapchains the game left behind
    pthread_mutex_lock(&lock);
    struct swapchain **p = &swapchains, *s, *mine = NULL;
    while ((s = *p)) {
        if (s->dev == d) {
            *p = s->next;
            s->next = mine;
            mine = s;
        } else {
            p = &s->next;
        }
    }
    pthread_mutex_unlock(&lock);
    while ((s = mine)) {
        mine = s->next;
        sc_destroy(s);
    }
    dev_free_pipelines(d);
    d->DestroyDevice(device, alloc);
    free(d->families);
    free(d);
}

static VKAPI_ATTR void VKAPI_CALL GetDeviceQueue(VkDevice device, uint32_t family, uint32_t index, VkQueue *out)
{
    struct dev *d = find_dev(KEY(device));
    d->GetDeviceQueue(device, family, index, out);
    note_queue(d, *out, family);
}

static VKAPI_ATTR void VKAPI_CALL GetDeviceQueue2(VkDevice device, const VkDeviceQueueInfo2 *info, VkQueue *out)
{
    struct dev *d = find_dev(KEY(device));
    d->GetDeviceQueue2(device, info, out);
    note_queue(d, *out, info->queueFamilyIndex);
}

static PFN_vkVoidFunction intercept(const char *name);

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device, const char *name)
{
    struct dev *d = find_dev(KEY(device));
    PFN_vkVoidFunction next = d ? d->gdpa(device, name) : NULL;
    if (!next)
        return NULL;  // not enabled on this device (swapchain functions without the extension)
    PFN_vkVoidFunction f = intercept(name);
    return f ? f : next;
}

static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetInstanceProcAddr(VkInstance instance, const char *name)
{
    if (!strcmp(name, "vkCreateInstance"))
        return (PFN_vkVoidFunction)CreateInstance;
    PFN_vkVoidFunction f = intercept(name);
    if (f || !instance)
        return f;
    if (!strcmp(name, "vkDestroyInstance"))
        return (PFN_vkVoidFunction)DestroyInstance;
    if (!strcmp(name, "vkCreateDevice"))
        return (PFN_vkVoidFunction)CreateDevice;
    struct inst *i = find_inst(KEY(instance));
    return i ? i->gipa(instance, name) : NULL;
}

static PFN_vkVoidFunction intercept(const char *name)
{
    static const struct { const char *name; PFN_vkVoidFunction f; } funcs[] = {
        { "vkGetInstanceProcAddr", (PFN_vkVoidFunction)GetInstanceProcAddr },
        { "vkGetDeviceProcAddr", (PFN_vkVoidFunction)GetDeviceProcAddr },
        { "vkDestroyDevice", (PFN_vkVoidFunction)DestroyDevice },
        { "vkGetDeviceQueue", (PFN_vkVoidFunction)GetDeviceQueue },
        { "vkGetDeviceQueue2", (PFN_vkVoidFunction)GetDeviceQueue2 },
        { "vkCreateSwapchainKHR", (PFN_vkVoidFunction)CreateSwapchainKHR },
        { "vkDestroySwapchainKHR", (PFN_vkVoidFunction)DestroySwapchainKHR },
        { "vkAcquireNextImageKHR", (PFN_vkVoidFunction)AcquireNextImageKHR },
        { "vkAcquireNextImage2KHR", (PFN_vkVoidFunction)AcquireNextImage2KHR },
        { "vkQueuePresentKHR", (PFN_vkVoidFunction)QueuePresentKHR },
    };
    for (size_t i = 0; i < sizeof(funcs) / sizeof(*funcs); i++)
        if (!strcmp(name, funcs[i].name))
            return funcs[i].f;
    return NULL;
}

EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *v)
{
    if (v->loaderLayerInterfaceVersion < 2)
        return VK_ERROR_INITIALIZATION_FAILED;
    v->loaderLayerInterfaceVersion = 2;
    v->pfnGetInstanceProcAddr = GetInstanceProcAddr;
    v->pfnGetDeviceProcAddr = GetDeviceProcAddr;
    v->pfnGetPhysicalDeviceProcAddr = NULL;
    return VK_SUCCESS;
}
