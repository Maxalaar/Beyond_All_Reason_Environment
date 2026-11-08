/* BridgeAI: Reinforcement Learning Bridge for the Spring/Recoil engine.
 *
 * Runs as a Skirmish AI on the first agent team; the other agent teams, if any (self-play), run NullAI.
 * Every decision_interval frames, it collects the state of every unit (its alliance's and the enemies',
 * all visible with full vision), sends it to Python over a TCP socket (blocking), receives the orders of
 * every agent and passes them on — no server-lead delay, exact gymnasium loop.
 *
 * A Skirmish AI can only order its own team's units, so resets, orders and the current order of each
 * unit all go through the synced gadget (reinforcement_learning_scenario.lua), via COMMAND_CALL_LUA_RULES
 * which invokes gadget:RecvSkirmishAIMessage synchronously, in the same frame.
 *
 * AI options (from [AIOPTIONS] in the start script):
 *   port              TCP port Python is listening on
 *   decision_interval Frames between decisions (default 32)
 *   attack_snap_radius Snap radius in game units for "attack" commands (default 60)
 */

/* BUILDING_AI and BUILDING_SKIRMISH_AI are passed via -D compiler flags */
#ifndef BUILDING_AI
#  define BUILDING_AI
#endif
#ifndef BUILDING_SKIRMISH_AI
#  define BUILDING_SKIRMISH_AI
#endif

#define _POSIX_C_SOURCE 200809L

#include "ExternalAI/Interface/aidefines.h"
#include "ExternalAI/Interface/AISEvents.h"
#include "ExternalAI/Interface/AISCommands.h"
#include "ExternalAI/Interface/SSkirmishAICallback.h"

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <math.h>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>

#define SQUARE_SIZE       8
#define FIRST_FRAME       30   /* wait for game setup before contacting Python */
#define MAX_UNITS         32000 /* the engine's limit (MAX_UNITS in Sim/Misc/GlobalConstants.h) */
#define MAX_UNIT_TYPES    4096
#define RECEIVE_CHUNK     65536

/* A text that grows as needed: nothing the bridge sends or receives has a maximum size. */
typedef struct {
    char  *data;
    size_t length;
    size_t capacity;
} Buffer;

/* ---- Global state -------------------------------------------------------- */

static const struct SSkirmishAICallback *cb = NULL;
static int ai_id = -1;

/* TCP */
static int sock_fd = -1;
/* Simple line reader state */
static Buffer recv_buffer;
static size_t recv_start = 0;
static size_t recv_end   = 0;

/* Config from AI options */
static int port              = 0;
static int decision_interval = 32;
static float snap_radius     = 60.0f;
static int terrain_w         = 64;
static int terrain_h         = 64;

/* Map */
static float map_x = 1.0f;  /* in game units (elmos) */
static float map_z = 1.0f;
static int map_width_sq  = 128;  /* map width in squares (8 elmos each) */
static int map_height_sq = 128;

/* Number of BAR armor types, queried from the engine in EVENT_INIT (STATIC API). */
static int num_armor_types = 15;

/* Category bits of the game (alldefs_post.lua decides which units are in which category): a unit's categories tell
 * aircraft, ships, hovercraft and submarines apart. Read once at initialisation; 0 if the game has no such category. */
static int category_aircraft, category_ship, category_hovercraft, category_underwater, category_amphibious,
           category_surface;
/* A weapon mount hits a unit when its onlytargetcategory shares a bit with the unit's categories. It can hit air
 * when it shares one with an aircraft of the game: with the union of the categories of all aircraft (and likewise
 * for the units on the surface and those under water). NOTSUB, for one, is no union of the bits above. Under water,
 * the weapon must also be a water weapon (torpedoes). Not checked, as the engine does not: a bomb allowed to target
 * aircraft (NOTSUB) falls without hitting them. */
static int targets_of_aircraft, targets_of_surface, targets_of_underwater;

static void read_categories(void) {
    category_aircraft   = cb->Game_getCategoryFlag(ai_id, "VTOL");
    category_ship       = cb->Game_getCategoryFlag(ai_id, "SHIP");
    category_hovercraft = cb->Game_getCategoryFlag(ai_id, "HOVER");
    category_underwater = cb->Game_getCategoryFlag(ai_id, "UNDERWATER");
    category_amphibious = cb->Game_getCategoryFlag(ai_id, "CANBEUW");
    category_surface    = cb->Game_getCategoryFlag(ai_id, "SURFACE");
    int count = cb->getUnitDefs(ai_id, NULL, 0);
    if (count <= 0) return;
    int *definitions = malloc(sizeof(int) * (size_t)count);
    if (definitions == NULL) return;
    count = cb->getUnitDefs(ai_id, definitions, count);
    for (int i = 0; i < count; i++) {
        int category = cb->UnitDef_getCategory(ai_id, definitions[i]);
        if (category & category_aircraft)   targets_of_aircraft   |= category;
        if (category & category_surface)    targets_of_surface    |= category;
        if (category & category_underwater) targets_of_underwater |= category;
    }
    free(definitions);
}

/* Episode */
typedef enum { S_INIT, S_RUNNING } BridgeState;
static BridgeState bridge_state = S_INIT;
static int episode             = -1;
static int episode_start_frame = 0;
static int prev_decision_frame = -1;
static int next_decision_frame = -1;
/* Deferred reset observation: newly created units are not registered in
 * getEnemyUnits until the frame after they are spawned, so we send the
 * first observation of each episode on the frame following the reset. */
static int pending_reset_obs   = 0;

/* Unit IDs returned by the gadget after reset (comma-separated) */
static Buffer spawned_units;

/* Current order of every unit, from the gadget: "<unit>,<command>,<x>,<z>;..." */
static Buffer commands;

/* Observation write buffer */
static Buffer obs;

/* Receive line buffer */
static Buffer line;

/* ---- Logging ------------------------------------------------------------- */

static void log_msg(const char *msg) {
    cb->Log_log(ai_id, msg);
}

/* What the bridge cannot go on without: the engine stops, and Python reports its log. */
static void fatal(const char *msg) {
    log_msg(msg);
    abort();
}

/* ---- Buffers ------------------------------------------------------------- */

/* Room for ``extra`` more characters and the final '\0'. */
static void buffer_reserve(Buffer *buffer, size_t extra) {
    size_t needed = buffer->length + extra + 1;
    if (needed <= buffer->capacity) return;
    size_t capacity = buffer->capacity ? buffer->capacity : RECEIVE_CHUNK;
    while (capacity < needed) capacity *= 2;
    char *data = (char *)realloc(buffer->data, capacity);
    if (!data) fatal("[BridgeAI] out of memory");
    buffer->data = data;
    buffer->capacity = capacity;
}

static void buffer_clear(Buffer *buffer) {
    buffer_reserve(buffer, 0);
    buffer->length = 0;
    buffer->data[0] = '\0';
}

static void buffer_append(Buffer *buffer, const char *text, size_t length) {
    buffer_reserve(buffer, length);
    memcpy(buffer->data + buffer->length, text, length);
    buffer->length += length;
    buffer->data[buffer->length] = '\0';
}

static void buffer_format(Buffer *buffer, const char *fmt, ...) {
    va_list ap, measure;
    va_start(ap, fmt);
    va_copy(measure, ap);
    int length = vsnprintf(NULL, 0, fmt, measure);
    va_end(measure);
    if (length < 0) fatal("[BridgeAI] cannot format a message");
    buffer_reserve(buffer, (size_t)length);
    vsnprintf(buffer->data + buffer->length, (size_t)length + 1, fmt, ap);
    va_end(ap);
    buffer->length += (size_t)length;
}

/* ---- JSON write helpers -------------------------------------------------- */

static void obs_reset(void) { buffer_clear(&obs); }

static void obs_str(const char *s) { buffer_append(&obs, s, strlen(s)); }

#define obs_printf(...) buffer_format(&obs, __VA_ARGS__)

/* ---- JSON read helpers --------------------------------------------------- */

/* Return pointer to value after "key": in JSON, or NULL. */
static const char *jfind(const char *json, const char *key) {
    char search[128];
    snprintf(search, sizeof(search), "\"%s\":", key);
    return strstr(json, search);
}

static int jstr(const char *json, const char *key, char *out, int maxlen) {
    char search[128];
    snprintf(search, sizeof(search), "\"%s\":\"", key);
    const char *p = strstr(json, search);
    if (!p) return 0;
    p += strlen(search);
    int i = 0;
    while (*p && *p != '"' && i < maxlen - 1) out[i++] = *p++;
    out[i] = '\0';
    return 1;
}

static int jint(const char *json, const char *key, int def) {
    const char *p = jfind(json, key);
    if (!p) return def;
    p = strchr(p, ':');
    if (!p) return def;
    return atoi(p + 1);
}

/* Advance past one JSON object { ... } starting at *p; return pointer after }. */
static const char *skip_object(const char *p) {
    int depth = 0;
    while (*p) {
        if (*p == '{') depth++;
        else if (*p == '}') { depth--; if (depth == 0) return p + 1; }
        else if (*p == '"') { p++; while (*p && *p != '"') { if (*p == '\\') p++; p++; } }
        p++;
    }
    return p;
}

/* Find start of array value for key, return pointer just after '['. */
static const char *jarray_start(const char *json, const char *key) {
    char search[128];
    snprintf(search, sizeof(search), "\"%s\":[", key);
    const char *p = strstr(json, search);
    if (!p) return NULL;
    return p + strlen(search);
}

/* ---- TCP ----------------------------------------------------------------- */

static int tcp_connect(int p) {
    sock_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (sock_fd < 0) return 0;
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)p);
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (connect(sock_fd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        close(sock_fd); sock_fd = -1; return 0;
    }
    recv_start = recv_end = 0;
    return 1;
}

/* A long message may leave in several sends. */
static void send_all(const char *data, size_t length) {
    while (length > 0) {
        ssize_t sent = send(sock_fd, data, length, 0);
        if (sent <= 0) return; /* the connection is lost: the next read says so */
        data += sent;
        length -= (size_t)sent;
    }
}

static void tcp_send(void) {
    buffer_append(&obs, "\n", 1);
    send_all(obs.data, obs.length);
}

/* Read one newline-terminated line into line. Returns 1 on success. */
static int tcp_recv(void) {
    size_t scanned = recv_start;
    while (1) {
        /* Scan buffered data for newline */
        const char *newline = (recv_end > scanned) ? memchr(recv_buffer.data + scanned, '\n', recv_end - scanned) : NULL;
        if (newline) {
            size_t length = (size_t)(newline - (recv_buffer.data + recv_start));
            buffer_clear(&line);
            buffer_append(&line, recv_buffer.data + recv_start, length);
            recv_start += length + 1;
            return 1;
        }
        /* No newline yet: compact and read more */
        size_t remaining = recv_end - recv_start;
        recv_buffer.length = 0;
        buffer_reserve(&recv_buffer, remaining + RECEIVE_CHUNK);
        if (remaining > 0)
            memmove(recv_buffer.data, recv_buffer.data + recv_start, remaining);
        recv_start = 0;
        recv_end   = remaining;
        scanned    = remaining;
        ssize_t n = recv(sock_fd, recv_buffer.data + recv_end, RECEIVE_CHUNK, 0);
        if (n <= 0) return 0;
        recv_end += (size_t)n;
    }
}

/* ---- Unit helpers -------------------------------------------------------- */

/* Append one unit's JSON object to obs[]. */
static void append_unit(int uid, int team_id) {
    float pos[3] = {0};
    float vel[3] = {0};
    cb->Unit_getPos(ai_id, uid, pos);
    cb->Unit_getVel(ai_id, uid, vel);
    float health  = cb->Unit_getHealth(ai_id, uid);
    int   def_id  = cb->Unit_getDef(ai_id, uid);
    float max_hp  = (def_id >= 0) ? cb->UnitDef_getHealth(ai_id, def_id) : 0.0f;
    const char *uname = (def_id >= 0) ? cb->UnitDef_getName(ai_id, def_id) : "unknown";

    obs_printf(
        "{\"id\":%d,\"team\":%d,\"unit\":\"%s\","
        "\"x\":%.6f,\"z\":%.6f,"
        "\"velocity_x\":%.6f,\"velocity_z\":%.6f,"
        "\"health\":%.2f,\"maximum_health\":%.2f}",
        uid, team_id, uname,
        pos[0] / map_x, pos[2] / map_z,
        vel[0],         vel[2],
        health, max_hp
    );
}

/* Ask the gadget for a request's answer: "rl_<request>|<argument>", the answer written to response. */
static void call_gadget(const char *message, char *response) {
    memset(response, 0, MAX_RESPONSE_SIZE);
    struct SCallLuaRulesCommand lcmd = { message, -1, response };
    cb->Engine_handleCommand(ai_id, COMMAND_TO_ID_ENGINE, -1, COMMAND_CALL_LUA_RULES, &lcmd);
}

/* An answer too long for one response, asked of the gadget in chunks ("<next index>|<entries>", next -1 at the end):
 * the entries joined by separator. */
static void read_chunks(const char *request, char separator, Buffer *result) {
    char message[64];
    char response[MAX_RESPONSE_SIZE];
    int next = 0;
    buffer_clear(result);
    while (next >= 0) {
        snprintf(message, sizeof(message), "%s|%d", request, next);
        call_gadget(message, response);
        char *entries = strchr(response, '|');
        next = atoi(response);
        if (!entries) break;
        entries++;
        size_t n = strlen(entries);
        if (n > 0) {
            if (result->length > 0) buffer_append(result, &separator, 1);
            buffer_append(result, entries, n);
        }
    }
}

/* Append unit_types dict entry for a given def_id / name, including per-weapon data. */
static void append_unit_type(int def_id, const char *name, int *first) {
    if (def_id < 0) return;
    float speed    = cb->UnitDef_getSpeed(ai_id, def_id);
    float wr       = cb->UnitDef_getMaxWeaponRange(ai_id, def_id);
    float sight    = cb->UnitDef_getLosRadius(ai_id, def_id);
    float max_hp   = cb->UnitDef_getHealth(ai_id, def_id);
    int   armor_t  = cb->UnitDef_getArmorType(ai_id, def_id);
    int   can_move = cb->UnitDef_isMoveDataAvailable(ai_id, def_id) ? 1 : 0;
    int   category = cb->UnitDef_getCategory(ai_id, def_id);
    if (!(*first)) obs_str(",");
    obs_printf(
        "\"%s\":{\"speed\":%.4f,\"weapon_range\":%.4f,\"sight\":%.4f,"
        "\"maximum_health\":%.2f,\"armor_type\":%d,\"can_move\":%d,"
        "\"is_aircraft\":%d,\"is_ship\":%d,\"is_hovercraft\":%d,\"is_underwater\":%d,\"is_amphibious\":%d,"
        "\"weapons\":[",
        name, speed, wr, sight, max_hp, armor_t, can_move,
        (category & category_aircraft) != 0, (category & category_ship) != 0, (category & category_hovercraft) != 0,
        (category & category_underwater) != 0, (category & category_amphibious) != 0);

    int n_mounts = cb->UnitDef_getWeaponMounts(ai_id, def_id);
    if (n_mounts < 0) n_mounts = 0;
    int w_first = 1;
    int n_at = (num_armor_types > 32) ? 32 : num_armor_types;
    for (int m = 0; m < n_mounts; m++) {
        int wdef_id = cb->UnitDef_WeaponMount_getWeaponDef(ai_id, def_id, m);
        if (wdef_id < 0) continue;
        float wrange  = cb->WeaponDef_getRange(ai_id, wdef_id);
        float wreload = cb->WeaponDef_getReload(ai_id, wdef_id);
        float waoe    = cb->WeaponDef_getAreaOfEffect(ai_id, wdef_id);
        int   wpar    = cb->WeaponDef_isParalyzer(ai_id, wdef_id) ? 1 : 0;
        int   targets = cb->UnitDef_WeaponMount_getOnlyTargetCategory(ai_id, def_id, m);
        /* As the engine's CWeapon::TestTarget: the categories first, then only a water weapon fires under water. */
        int   water   = cb->WeaponDef_isWaterWeapon(ai_id, wdef_id) ? 1 : 0;
        float dmg[32] = {0.0f};
        int   n_got   = cb->WeaponDef_Damage_getTypes(ai_id, wdef_id, dmg, n_at);
        if (n_got < 0) n_got = 0;
        if (!w_first) obs_str(",");
        obs_printf("{\"range\":%.2f,\"reload\":%.4f,\"aoe\":%.2f,\"paralyzed\":%d,"
                   "\"targets_air\":%d,\"targets_surface\":%d,\"targets_underwater\":%d,"
                   "\"damage_per_type\":[", wrange, wreload, waoe, wpar,
                   (targets & targets_of_aircraft) != 0, (targets & targets_of_surface) != 0,
                   water && (targets & targets_of_underwater) != 0);
        for (int t = 0; t < n_at; t++) {
            float d = (t < n_got) ? dmg[t] : 0.0f;
            if (t > 0) obs_str(",");
            obs_printf("%.2f", d);
        }
        obs_str("]}");
        w_first = 0;
    }
    obs_str("]}");
    *first = 0;
}

/* ---- Terrain ------------------------------------------------------------- */

/* Sample the heightmap at terrain_w x terrain_h evenly spaced points and send
 * a {"type":"terrain","width":W,"height":H,"data":[h,s,w,...]} message.
 * Channels per cell: normalised height (raw/1000), slope squashed to [0,1),
 * water mask (1.0 if below sea level).  Row-major: j (north→south) outer. */
static void send_terrain(void) {
    float cell_x = map_x / terrain_w;
    float cell_z = map_z / terrain_h;

    float *heights = (float *)malloc(terrain_w * terrain_h * sizeof(float));
    if (!heights) return;

    for (int j = 0; j < terrain_h; j++) {
        for (int i = 0; i < terrain_w; i++) {
            heights[j * terrain_w + i] =
                cb->Map_getElevationAt(ai_id,
                                       (i + 0.5f) * cell_x,
                                       (j + 0.5f) * cell_z);
        }
    }

    /* generous upper bound: "%.4f,%.4f,%.1f," = ~20 chars per cell */
    int buf_size = terrain_w * terrain_h * 24 + 256;
    char *buf = (char *)malloc(buf_size);
    if (!buf) { free(heights); return; }

    int pos = snprintf(buf, buf_size,
        "{\"type\":\"terrain\",\"width\":%d,\"height\":%d,\"data\":[",
        terrain_w, terrain_h);

    for (int j = 0; j < terrain_h; j++) {
        for (int i = 0; i < terrain_w; i++) {
            float h = heights[j * terrain_w + i];

            /* Normalised height: sea level = 0, typical range [-1, ~2] */
            float h_norm   = h / 1000.0f;
            float is_water = (h < 0.0f) ? 1.0f : 0.0f;

            /* Slope via central differences (height per elmo, dimensionless) */
            float hl = (i > 0)            ? heights[j * terrain_w + (i - 1)] : h;
            float hr = (i < terrain_w - 1) ? heights[j * terrain_w + (i + 1)] : h;
            float hu = (j > 0)            ? heights[(j - 1) * terrain_w + i] : h;
            float hd = (j < terrain_h - 1) ? heights[(j + 1) * terrain_w + i] : h;
            int   di = (i > 0 && i < terrain_w - 1) ? 2 : 1;
            int   dj = (j > 0 && j < terrain_h - 1) ? 2 : 1;
            float dh_x = (hr - hl) / ((float)di * cell_x);
            float dh_z = (hd - hu) / ((float)dj * cell_z);
            float slope = sqrtf(dh_x * dh_x + dh_z * dh_z);
            float slope_norm = slope / (1.0f + slope);  /* squash to [0, 1) */

            int last = (j == terrain_h - 1 && i == terrain_w - 1);
            pos += snprintf(buf + pos, buf_size - pos,
                "%.4f,%.4f,%.1f%s",
                h_norm, slope_norm, is_water, last ? "" : ",");
        }
    }
    pos += snprintf(buf + pos, buf_size - pos, "]}\n");
    send_all(buf, (size_t)pos);
    free(buf);
    free(heights);
}

/* ---- Observation --------------------------------------------------------- */

static void send_observation(int frame, int frames_since_prev) {
    /* Collect all units: this alliance's (own team included) and the enemies' */
    static int own_ids[MAX_UNITS], enemy_ids[MAX_UNITS];
    int n_own, n_enemy;
    n_own   = cb->getFriendlyUnits(ai_id, own_ids,   MAX_UNITS);
    n_enemy = cb->getEnemyUnits(ai_id, enemy_ids, MAX_UNITS);
    if (n_own   < 0) n_own   = 0;
    if (n_enemy < 0) n_enemy = 0;

    obs_reset();
    obs_printf(
        "{\"type\":\"observation\",\"episode\":%d,\"frame\":%d,"
        "\"episode_frame\":%d,\"frames_since_previous_decision\":%d,"
        "\"spawned_units\":\"%s\",\"late_actions\":0,\"maximum_lead\":0,"
        "\"units\":[",
        episode, frame,
        frame - episode_start_frame, frames_since_prev,
        spawned_units.data
    );
    buffer_clear(&spawned_units); /* clear after first observation */

    /* Allied units first, then enemies */
    for (int i = 0; i < n_own; i++) {
        if (i > 0) obs_str(",");
        int team_id = cb->Unit_getTeam(ai_id, own_ids[i]);
        append_unit(own_ids[i], team_id);
    }
    for (int i = 0; i < n_enemy; i++) {
        if (n_own > 0 || i > 0) obs_str(",");
        int team_id = cb->Unit_getTeam(ai_id, enemy_ids[i]);
        append_unit(enemy_ids[i], team_id);
    }
    obs_str("],\"unit_types\":{");

    /* Collect unique unit defs */
    static int seen_defs[MAX_UNIT_TYPES];
    int n_seen = 0;
    int first = 1;
    for (int pass = 0; pass < 2; pass++) {
        int *ids = (pass == 0) ? own_ids : enemy_ids;
        int  cnt = (pass == 0) ? n_own  : n_enemy;
        for (int i = 0; i < cnt; i++) {
            int def_id = cb->Unit_getDef(ai_id, ids[i]);
            if (def_id < 0) continue;
            const char *name = cb->UnitDef_getName(ai_id, def_id);
            int already = 0;
            for (int j = 0; j < n_seen; j++) {
                if (seen_defs[j] == def_id) { already = 1; break; }
            }
            if (!already) {
                if (n_seen == MAX_UNIT_TYPES) fatal("[BridgeAI] too many unit types");
                seen_defs[n_seen] = def_id;
                n_seen++;
                append_unit_type(def_id, name, &first);
            }
        }
    }
    /* Current orders, from the gadget */
    read_chunks("rl_commands", ';', &commands);
    obs_str("},\"commands\":\"");
    obs_str(commands.data);
    obs_str("\"}");
    tcp_send();
}

/* ---- Actions ------------------------------------------------------------- */

static void apply_actions(void) {
    /* {"type":"actions","orders":"<unit>,<command>,<x>,<z>;..."}: the gadget gives every order. */
    static const char key[] = "\"orders\":\"";
    static Buffer message;
    char response[MAX_RESPONSE_SIZE];
    const char *orders = strstr(line.data, key);
    if (!orders) return;
    orders += sizeof(key) - 1;
    const char *end = strchr(orders, '"');
    if (!end || end == orders) return;
    buffer_clear(&message);
    buffer_format(&message, "rl_actions|%g|", snap_radius);
    buffer_append(&message, orders, (size_t)(end - orders));
    call_gadget(message.data, response);
}

/* ---- Reset --------------------------------------------------------------- */

/* Call the synced gadget to reset the scenario. The gadget destroys/spawns
 * units; the spawned unit IDs are then asked of it, comma-separated. */
static void call_gadget_reset(const char *reset_json) {
    /* Build the message: "rl_reset|episode|team,unit,x,z;...|fire0,move0,fire1,move1,..." */
    static Buffer msg;
    int ep = jint(reset_json, "episode", 0);
    episode = ep;
    buffer_clear(&msg);
    buffer_format(&msg, "rl_reset|%d|", ep);

    /* Spawns */
    const char *arr = jarray_start(reset_json, "spawns");
    if (arr) {
        const char *p = arr;
        int first = 1;
        while (*p && *p != ']') {
            while (*p && *p != '{' && *p != ']') p++;
            if (*p != '{') break;
            const char *obj_end = skip_object(p);
            char obj[256];
            int olen = (int)(obj_end - p);
            if (olen >= (int)sizeof(obj)) fatal("[BridgeAI] a spawn is too long");
            memcpy(obj, p, olen); obj[olen] = '\0';
            int team = jint(obj, "team", 0);
            char unit[64]; jstr(obj, "unit", unit, sizeof(unit));
            float sx = 0.5f, sz = 0.5f;
            const char *px = jfind(obj, "x"), *pz = jfind(obj, "z");
            if (px) sx = (float)atof(strchr(px, ':') + 1);
            if (pz) sz = (float)atof(strchr(pz, ':') + 1);
            buffer_format(&msg, "%s%d,%s,%.6f,%.6f", first ? "" : ";", team, unit, sx, sz);
            first = 0;
            p = obj_end;
        }
    }

    /* States: two per allyteam (fire, move; -1 keeps the unit's default), copied as they are. */
    buffer_append(&msg, "|", 1);
    const char *states_arr = jarray_start(reset_json, "states");
    if (states_arr) {
        const char *states_end = strchr(states_arr, ']');
        if (states_end) buffer_append(&msg, states_arr, (size_t)(states_end - states_arr));
    }

    char response[MAX_RESPONSE_SIZE];
    call_gadget(msg.data, response);
    read_chunks("rl_spawned", ',', &spawned_units);
}

/* Start a new episode from the "reset" message in line[]; its first observation goes on the next frame. */
static void start_episode(int frame) {
    call_gadget_reset(line.data);
    episode_start_frame = frame;
    prev_decision_frame = frame;
    next_decision_frame = frame + decision_interval;
    pending_reset_obs = 1;
}

/* ---- Main event handler -------------------------------------------------- */

EXPORT(int) handleEvent(int skirmishAIId, int topic, const void *data) {
    switch (topic) {

    case EVENT_INIT: {
        ai_id = skirmishAIId;
        const struct SInitEvent *e = (const struct SInitEvent *)data;
        cb = e->callback;
        buffer_clear(&spawned_units);
        buffer_clear(&commands);
        buffer_clear(&obs);
        buffer_clear(&line);

        /* Read AI options */
        const char *port_str = cb->SkirmishAI_OptionValues_getValueByKey(ai_id, "port");
        if (port_str) port = atoi(port_str);
        const char *di_str  = cb->SkirmishAI_OptionValues_getValueByKey(ai_id, "decision_interval");
        if (di_str)  decision_interval = atoi(di_str);
        const char *sr_str  = cb->SkirmishAI_OptionValues_getValueByKey(ai_id, "attack_snap_radius");
        if (sr_str)  snap_radius = (float)atof(sr_str);
        const char *tw_str  = cb->SkirmishAI_OptionValues_getValueByKey(ai_id, "terrain_w");
        if (tw_str)  terrain_w = atoi(tw_str);
        const char *th_str  = cb->SkirmishAI_OptionValues_getValueByKey(ai_id, "terrain_h");
        if (th_str)  terrain_h = atoi(th_str);

        /* Map size in game units */
        map_width_sq  = cb->Map_getWidth(ai_id);
        map_height_sq = cb->Map_getHeight(ai_id);
        map_x = (float)(map_width_sq  * SQUARE_SIZE);
        map_z = (float)(map_height_sq * SQUARE_SIZE);

        /* Armor type count is a static global property of the game. */
        int n_armor = cb->WeaponDef_getNumDamageTypes(ai_id);
        if (n_armor > 0) num_armor_types = n_armor;

        read_categories();

        if (!tcp_connect(port)) {
            log_msg("[BridgeAI] cannot connect to Python");
            return -1;
        }
        log_msg("[BridgeAI] connected to Python");
        break;
    }

    case EVENT_UPDATE: {
        const struct SUpdateEvent *e = (const struct SUpdateEvent *)data;
        int frame = e->frame;

        /* Send deferred post-reset observation: unit lists are stable one frame
         * after the reset, so newly spawned enemy units appear in getEnemyUnits. */
        if (pending_reset_obs) {
            pending_reset_obs = 0;
            send_observation(frame, 0);
            if (!tcp_recv()) { log_msg("[BridgeAI] connection lost"); return -1; }
            char type[32]; jstr(line.data, "type", type, sizeof(type));
            if (strcmp(type, "quit") == 0) { log_msg("[BridgeAI] quit"); return -1; }
            if (strcmp(type, "actions") == 0) apply_actions();
            /* A reset right after a reset (RLlib does it, e.g. evaluation's force_reset): a new episode again. */
            else if (strcmp(type, "reset") == 0) start_episode(frame);
            break;
        }

        if (bridge_state == S_INIT) {
            if (frame < FIRST_FRAME) break;

            /* First contact: announce map size + armor type count, then terrain, then reset */
            obs_reset();
            obs_printf("{\"type\":\"ready\",\"frame\":%d,\"num_armor_types\":%d,\"map\":"
                       "{\"size_x\":%.1f,\"size_z\":%.1f,\"name\":\"\"},"  /* name unused */
                       "\"category_flags\":{\"VTOL\":%d,\"SHIP\":%d,\"HOVER\":%d,\"UNDERWATER\":%d,"
                       "\"CANBEUW\":%d,\"SURFACE\":%d}}",
                       frame, num_armor_types, map_x, map_z, category_aircraft, category_ship, category_hovercraft,
                       category_underwater, category_amphibious, category_surface);
            tcp_send();
            send_terrain();

            if (!tcp_recv()) { log_msg("[BridgeAI] connection lost"); return -1; }
            char type[32]; jstr(line.data, "type", type, sizeof(type));
            if (strcmp(type, "quit") == 0) { log_msg("[BridgeAI] quit"); return -1; }
            if (strcmp(type, "reset") != 0) break;

            start_episode(frame);
            bridge_state = S_RUNNING;
        }
        else if (bridge_state == S_RUNNING) {
            if (frame < next_decision_frame) break;

            int frames_since = frame - prev_decision_frame;
            prev_decision_frame = frame;
            next_decision_frame = frame + decision_interval;

            send_observation(frame, frames_since);
            if (!tcp_recv()) { log_msg("[BridgeAI] connection lost"); return -1; }

            char type[32]; jstr(line.data, "type", type, sizeof(type));
            if (strcmp(type, "quit") == 0) { log_msg("[BridgeAI] quit"); return -1; }
            if (strcmp(type, "actions") == 0) {
                apply_actions();
            } else if (strcmp(type, "reset") == 0) {
                start_episode(frame);
            }
        }
        break;
    }

    case EVENT_RELEASE: {
        if (sock_fd >= 0) { close(sock_fd); sock_fd = -1; }
        break;
    }

    default:
        break;
    }
    return 0;
}
