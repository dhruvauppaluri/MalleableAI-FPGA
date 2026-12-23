// One accelerator serving a stream of requests, at the granularity of turns.
//
// A turn advances one position, or two positions that share every weight pass. Its time
// comes from a cost table: single(ctx) and shared(ctx a, ctx b). A setting decides which
// positions the next turn takes. It is held for one epoch, then chosen again.
//
//   0  decode first, one position a turn        shortest gaps between tokens
//   1  decode first, two positions a turn       more throughput, longer gaps
//   2  one prompt and one decode position       both make progress
//   3  prompts first, two positions a turn      shortest wait for a first token
//  -k  the queue rule: setting 1 while at least k requests are present, else setting 0,
//      decided anew before every turn
//
// The price of a schedule is the time requests spend waiting for a first token, plus
// `late` times the time by which running streams exceed the gap limit.
#include <string.h>
#define LIVE 16
typedef struct { double arrival, last; int prompt, output, ctx, id; } Request;
typedef struct {
    double now, price, busy; int next, live, finished, turns, positions, arrived; Request r[LIVE];
} State;
typedef struct { double single0, single1, shared0, shared1, gap, late; } Cost;
typedef struct { int n; const double *arrival; const int *prompt, *output; } Trace;
typedef struct { double *first, *gaps; int ngaps, cap; } Log;

int state_size(void) { return sizeof(State); }

static void admit(State *s, const Trace *t) {
    while (s->next < t->n && t->arrival[s->next] <= s->now && s->live < LIVE) {
        int i = s->next++;
        s->r[s->live++] = (Request){t->arrival[i], t->arrival[i], t->prompt[i], t->output[i], 0, i};
        s->arrived++;
    }
}

// The request of one kind that has waited longest, other than `skip`.
static int oldest(const State *s, int prompt, int skip) {
    int best = -1;
    for (int i = 0; i < s->live; i++)
        if (i != skip && (s->r[i].prompt > 0) == prompt && (best < 0 || s->r[i].last < s->r[best].last)) best = i;
    return best;
}

// Waiting time priced over [from, to]; requests still outside count too.
static double wait_price(const State *s, const Trace *t, const Cost *c, double from, double to) {
    double p = 0;
    for (int i = 0; i < s->live; i++) {
        const Request *r = &s->r[i];
        if (r->prompt > 0) p += to - from;
        else {
            double due = r->last + c->gap, start = due > from ? due : from;
            if (to > start) p += c->late * (to - start);
        }
    }
    for (int i = s->next; i < t->n && t->arrival[i] < to; i++) p += to - (t->arrival[i] > from ? t->arrival[i] : from);
    return p;
}

static int present(const State *s, const Trace *t) {
    int n = s->live;
    for (int i = s->next; i < t->n && t->arrival[i] <= s->now; i++) n++;
    return n;
}

static void turn(State *s, const Trace *t, const Cost *c, int setting, Log *log) {
    if (setting < 0) setting = present(s, t) >= -setting;
    int a, b = -1, twice = 0;
    int d = oldest(s, 0, -1), p = oldest(s, 1, -1);
    if (setting == 0) a = d >= 0 ? d : p;
    else if (setting == 1) { a = d >= 0 ? d : p; b = d >= 0 ? oldest(s, 0, d) : -1; if (b < 0 && d >= 0) b = p; }
    else if (setting == 2) { a = p >= 0 ? p : d; b = p >= 0 ? d : oldest(s, 0, d); }
    else { a = p >= 0 ? p : d; b = p >= 0 ? -1 : oldest(s, 0, d); }
    if (b < 0 && s->r[a].prompt >= 2) twice = 1;           // two positions of one prompt
    int ca = s->r[a].ctx + 1, cb = twice ? ca + 1 : b >= 0 ? s->r[b].ctx + 1 : 0;
    double time = cb ? c->shared0 + c->shared1 * (ca + cb) : c->single0 + c->single1 * ca;
    double end = s->now + time;
    s->price += wait_price(s, t, c, s->now, end);
    s->now = end; s->busy += time; s->turns++; s->positions += cb ? 2 : 1;
    int pick[2] = {a, b};
    for (int k = 0; k < 2; k++) if (pick[k] >= 0) {
        Request *r = &s->r[pick[k]];
        int steps = twice ? 2 : 1;
        r->ctx += steps;
        if (r->prompt > 0) {
            r->prompt -= steps;
            if (r->prompt == 0) { r->output--; if (log) log->first[r->id] = end - r->arrival; }
        } else {
            if (log && log->ngaps < log->cap) log->gaps[log->ngaps++] = end - r->last;
            r->output--;
        }
        r->last = end;
    }
    for (int i = s->live - 1; i >= 0; i--)
        if (s->r[i].prompt == 0 && s->r[i].output <= 0) { s->r[i] = s->r[--s->live]; s->finished++; }
}

// Run one setting until `until` or until every request has finished.
void run(State *s, const Trace *t, const Cost *c, int setting, double until, Log *log) {
    while (s->now < until && (s->live || s->next < t->n)) {
        admit(s, t);
        if (!s->live) { double a = t->arrival[s->next]; s->now = a < until ? a : until; continue; }
        turn(s, t, c, setting, log);
    }
}

// Price of holding each setting for one epoch and `after` from then to the horizon,
// with the arrivals that really follow.
void branch(const State *s, const Trace *t, const Cost *c, int n, const int *settings, double epoch, double horizon, int after, double *price) {
    for (int u = 0; u < n; u++) {
        State x = *s;
        run(&x, t, c, settings[u], s->now + epoch, 0);
        run(&x, t, c, after, s->now + horizon, 0);
        price[u] = x.price - s->price;
    }
}

// What the scheduler can see: nothing about arrivals to come.
void observe(const State *s, const Trace *t, double *x) {
    double decode = 0, prompt = 0, left = 0, ctx = 0, oldest_wait = 0, oldest_gap = 0; int outside = 0;
    for (int i = 0; i < s->live; i++) {
        const Request *r = &s->r[i]; ctx += r->ctx;
        if (r->prompt > 0) { prompt++; left += r->prompt; if (s->now - r->arrival > oldest_wait) oldest_wait = s->now - r->arrival; }
        else { decode++; if (s->now - r->last > oldest_gap) oldest_gap = s->now - r->last; }
    }
    for (int i = s->next; i < t->n && t->arrival[i] <= s->now; i++) outside++;
    double v[] = {decode, prompt, outside, left, ctx, oldest_wait, oldest_gap};
    memcpy(x, v, sizeof v);
}
