// Test of the device code on CPU threads: no GPU, no MPI.
// It does not test the transports, the kernel launch, or real GPU memory.

#include "device.h"
#include "schedules.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>

static int testFailures = 0;
static int testChecks = 0;

// The threads of one simulated block. More than 1, so that the test finds a missing
// barrier and a counter write by more than one thread.
static const int kThreads = 4;

// The host form of __syncthreads: each thread waits until all kThreads threads arrive.
struct SimBarrier {
    std::mutex mutex;
    std::condition_variable arrived;
    int waiting = 0;
    uint64_t round = 0;

    static void waitFor(void* self) { ((SimBarrier*)self)->wait(); }
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        uint64_t mine = round;
        if (++waiting == kThreads) {
            waiting = 0;
            round += 1;
            arrived.notify_all();
        } else {
            arrived.wait(lock, [&] { return round != mine; });
        }
    }
};

#define EXPECT(cond) \
    do { \
        ++testChecks; \
        if (!(cond)) { \
            if (testFailures < 20) fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++testFailures; \
        } \
    } while (0)

struct SimWorld {
    int nRanks;
    int nChannels;
    int nSlots;
    int slotBytes;

    std::vector<std::vector<int>> order;               // [channel][position] -> rank
    std::vector<PennyDevComm> comms;                   // one for each rank
    std::vector<std::vector<PennyDevChannel>> channels;  // [rank][channel]
    std::vector<uint32_t*> abortFlags;                 // one for each rank
    std::vector<void*> blocks;                         // all allocations, for the release

    template <typename U>
    U* alloc(size_t count) {
        U* p = (U*)calloc(count, sizeof(U));
        blocks.push_back(p);
        return p;
    }

    // mixedRings: channel c starts at rank c, and the odd channels go in the opposite direction.
    // [2026-12-19] Part 2 (tree), step 5 -- CHANGED: added treeArity. Each channel also gets
    //   a tree: a heap of that arity over the channel's ring order (on one node,
    //   pennyTreeLinks makes the arity-2 heap). Arity 4 uses PENNY_TREE_MAX_CHILDREN children.
    SimWorld(int ranks, int chans, int slots, int bytes, bool mixedRings = false,
             int treeArity = 2)
        : nRanks(ranks), nChannels(chans), nSlots(slots), slotBytes(bytes) {
        order.resize(nChannels);
        for (int c = 0; c < nChannels; ++c) {
            for (int p = 0; p < nRanks; ++p) {
                int rank = p;
                if (mixedRings) {
                    rank = (c % 2 == 0) ? (c + p) % nRanks : ((c - p) % nRanks + nRanks) % nRanks;
                }
                order[c].push_back(rank);
            }
        }
        comms.resize(nRanks);
        channels.resize(nRanks);
        for (int r = 0; r < nRanks; ++r) {
            channels[r].resize(nChannels);
            for (int c = 0; c < nChannels; ++c) {
                channels[r][c].peers = alloc<PennyDevPeer*>(nRanks);
            }
            abortFlags.push_back(alloc<uint32_t>(1));
        }

        for (int c = 0; c < nChannels; ++c) {
            for (int p = 0; p < nRanks; ++p) {
                int r = order[c][p];
                int next = order[c][(p + 1) % nRanks];
                int prev = order[c][(p + nRanks - 1) % nRanks];
                channels[r][c].ring.prev = prev;
                channels[r][c].ring.next = next;
                channels[r][c].ring.index = p;
                connect(r, c, next);  // [2026-12-19] CHANGED: moved into connect()
            }
        }

        // ====================================================================
        // [2026-12-19] Part 2 (tree), step 5 -- ADDED: the tree of each channel
        //   Position p in the ring order has parent (p - 1) / arity and children
        //   arity * p + 1 ... arity * p + arity. A send and a recv connection on
        //   each edge, shared with the ring where the ring already has one (as
        //   pennyChannelConnect does).
        // ====================================================================
        for (int c = 0; c < nChannels; ++c) {
            for (int p = 0; p < nRanks; ++p) {
                PennyDevTree* tree = &channels[order[c][p]][c].tree;
                tree->parent = (p == 0) ? -1 : order[c][(p - 1) / treeArity];
                tree->nChildren = 0;
                for (int k = 1; k <= treeArity; ++k) {
                    int child = treeArity * p + k;
                    if (child < nRanks) tree->children[tree->nChildren++] = order[c][child];
                }
                for (int k = 0; k < tree->nChildren; ++k) {
                    connect(order[c][p], c, tree->children[k]);
                    connect(tree->children[k], c, order[c][p]);
                }
            }
        }
        // ======================== end [2026-12-19] ==========================

        for (int r = 0; r < nRanks; ++r) {
            PennyDevComm* comm = &comms[r];
            comm->rank = r;
            comm->nRanks = nRanks;
            comm->nSlots = nSlots;
            comm->slotBytes = slotBytes;
            comm->nChannels = nChannels;
            comm->channels = channels[r].data();
            comm->abortFlag = abortFlags[r];
        }
    }

    ~SimWorld() {
        for (void* p : blocks) free(p);
    }

    // ========================================================================
    // [2026-12-19] Part 2 (tree), step 5 -- ADDED: connect()
    //   Makes the connection from `from` to `to` on `channel`, once.
    // ========================================================================
    void connect(int from, int channel, int to) {
        if (peer(from, channel, to)->send.slots != nullptr) return;
        PennyDevConn conn = {};
        conn.sizes = alloc<uint32_t>(nSlots);
        conn.slots = alloc<char>((size_t)nSlots * slotBytes);
        conn.head = alloc<uint64_t>(1);
        conn.tail = alloc<uint64_t>(1);
        conn.step = 0;
        peer(from, channel, to)->send = conn;
        peer(to, channel, from)->recv = conn;
    }
    // ======================== end [2026-12-19] ==============================

    PennyDevPeer* peer(int rank, int channel, int other) {
        PennyDevPeer** slot = &channels[rank][channel].peers[other];
        if (*slot == nullptr) *slot = alloc<PennyDevPeer>(1);
        return *slot;
    }

    // Returns the number of blocks that stopped with an abort.
    template <typename T>
    int run(const std::vector<PennyDevWork>& works, const std::vector<int>& ranks,
            int abortAfterMs = 0) {
        std::vector<int> aborted(nRanks * nChannels, 0);
        std::vector<std::thread> threads;
        // One simulated block for each rank and channel, with kThreads threads and a barrier.
        std::vector<SimBarrier> barriers(nRanks * nChannels);
        for (int r : ranks) {
            for (int c = 0; c < nChannels; ++c) {
                SimBarrier* barrier = &barriers[r * nChannels + c];
                for (int t = 0; t < kThreads; ++t) {
                    threads.emplace_back([this, &works, &aborted, barrier, r, c, t] {
                        pennyHostBarrier = SimBarrier::waitFor;
                        pennyHostBarrierArg = barrier;
                        pennyRunAllReduce<T>(&comms[r], &works[r], c, t, kThreads,
                                              &aborted[r * nChannels + c]);
                    });
                }
            }
        }
        if (abortAfterMs > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(abortAfterMs));
            for (int r = 0; r < nRanks; ++r) *abortFlags[r] = 1;
        }
        for (std::thread& t : threads) t.join();
        int count = 0;
        for (int a : aborted) count += a;
        return count;
    }

    // After a complete operation, each connection is empty and its two ends
    // are at the same step.
    // [2026-12-19] Part 2 (tree), step 5 -- CHANGED: checks every connection, ring and tree
    void checkConnectionsEmpty() {
        for (int c = 0; c < nChannels; ++c) {
            for (int r = 0; r < nRanks; ++r) {
                for (int other = 0; other < nRanks; ++other) {
                    PennyDevPeer* from = channels[r][c].peers[other];
                    if (from == nullptr || from->send.slots == nullptr) continue;
                    PennyDevConn* send = &from->send;
                    PennyDevConn* recv = &peer(other, c, r)->recv;
                    EXPECT(*send->head == *send->tail);
                    EXPECT(send->step == *send->tail);
                    EXPECT(recv->step == *recv->head);
                }
            }
        }
    }

    std::vector<int> allRanks() const {
        std::vector<int> ranks;
        for (int r = 0; r < nRanks; ++r) ranks.push_back(r);
        return ranks;
    }
};

template <typename T>
static T inputValue(int rank, size_t i) {
    return (T)((rank + 1) * 3 + (int)(i % 1000));
}

// [2026-12-19] Part 2 (tree), step 5 -- CHANGED: added `algorithm` (default: the ring)
template <typename T>
static void testAllReduce(SimWorld* world, size_t count, bool inPlace,
                          int algorithm = pennyAlgoRing) {
    int n = world->nRanks;
    std::vector<std::vector<T>> in(n), out(n);
    std::vector<PennyDevWork> works(n);
    for (int r = 0; r < n; ++r) {
        in[r].resize(count + 1);
        out[r].assign(count + 1, (T)-7);
        for (size_t i = 0; i < count; ++i) in[r][i] = inputValue<T>(r, i);
        in[r][count] = (T)-9;  // guard element after the data
        works[r] = {};
        works[r].algorithm = algorithm;  // [2026-12-19] CHANGED: was pennyAlgoRing
        works[r].input = in[r].data();
        works[r].output = inPlace ? in[r].data() : out[r].data();
        works[r].count = count;
    }
    EXPECT(world->run<T>(works, world->allRanks()) == 0);

    for (int r = 0; r < n; ++r) {
        const std::vector<T>& result = inPlace ? in[r] : out[r];
        size_t bad = 0;
        for (size_t i = 0; i < count; ++i) {
            T want = 0;
            for (int k = 0; k < n; ++k) want += inputValue<T>(k, i);
            if (result[i] != want) ++bad;
        }
        EXPECT(bad == 0);
        EXPECT(result[count] == (inPlace ? (T)-9 : (T)-7));  // no write after the data
        if (!inPlace) {
            size_t changed = 0;
            for (size_t i = 0; i < count; ++i) changed += (in[r][i] != inputValue<T>(r, i));
            EXPECT(changed == 0);  // the input did not change
        }
    }
    world->checkConnectionsEmpty();
}

// Each send records the bytes of data in its slot, for the net transport.
static void testSlotSizes() {
    SimWorld world(2, 1, 8, 64);
    testAllReduce<int64_t>(&world, 3, true);

    // 3 elements with 2 ranks: one chunk of 2 elements and one chunk of 1 element.
    // Each rank sends each chunk one time, in slots 0 and 1.
    uint64_t total = 0;
    for (int r = 0; r < 2; ++r) {
        const PennyDevConn* send = &world.peer(r, 0, 1 - r)->send;
        EXPECT(*send->tail == 2);
        for (int slot = 0; slot < 2; ++slot) {
            EXPECT(send->sizes[slot] == 8 || send->sizes[slot] == 16);
            total += send->sizes[slot];
        }
    }
    EXPECT(total == 2 * (16 + 8));
}

static void testAbort() {
    SimWorld world(3, 2, 8, 64);
    size_t count = 500;
    std::vector<std::vector<int64_t>> in(3, std::vector<int64_t>(count, 1));
    std::vector<PennyDevWork> works(3);
    for (int r = 0; r < 3; ++r) {
        works[r] = {};
        works[r].algorithm = pennyAlgoRing;
        works[r].input = in[r].data();
        works[r].output = in[r].data();
        works[r].count = count;
    }
    int aborted = world.run<int64_t>(works, {0, 1}, 100);
    EXPECT(aborted == 2 * world.nChannels);
}

int main() {
    const int rankCounts[] = {2, 3, 4, 5, 8};
    const int channelCounts[] = {1, 2, 3};
    const size_t counts[] = {0, 1, 2, 5, 17, 100, 1000};

    // Small slots, so that the step counters go around the slots many times.
    for (int n : rankCounts) {
        for (int c : channelCounts) {
            SimWorld world(n, c, 8, 64);
            // The same world for all sizes: each operation continues at the
            // steps where the previous operation stopped.
            for (size_t count : counts) {
                testAllReduce<int64_t>(&world, count, false);
                testAllReduce<int64_t>(&world, count, true);
            }
        }
    }

    // A different ring for each channel.
    for (int n : rankCounts) {
        SimWorld world(n, 3, 8, 64, true);
        for (size_t count : counts) {
            testAllReduce<int64_t>(&world, count, false);
            testAllReduce<int64_t>(&world, count, true);
        }
    }

    // The other data types, and a slot size that is not a multiple of the group.
    {
        SimWorld world(4, 2, 8, 96);
        testAllReduce<float>(&world, 777, false);
        testAllReduce<double>(&world, 777, true);
        testAllReduce<int32_t>(&world, 777, false);
    }

    // The real slot settings: 8 slots of 512 KiB.
    {
        SimWorld world(4, 2, 8, 512 * 1024);
        testAllReduce<float>(&world, 3000000, true);
    }

    // ========================================================================
    // [2026-12-19] Part 2 (tree), step 5 -- ADDED: the tree all-reduce
    //   Binary trees and arity-4 trees (the most children), rank counts that
    //   are not powers of two, several channels, a different tree for each
    //   channel, in place and not, other types, the real slot size, and ring
    //   and tree calls in turn on one world (shared connections).
    // ========================================================================
    const int treeRankCounts[] = {2, 3, 4, 5, 8, 9};
    for (int arity : {2, 4}) {
        for (int n : treeRankCounts) {
            for (int c : channelCounts) {
                SimWorld world(n, c, 8, 64, false, arity);
                for (size_t count : counts) {
                    testAllReduce<int64_t>(&world, count, false, pennyAlgoTree);
                    testAllReduce<int64_t>(&world, count, true, pennyAlgoTree);
                }
            }
        }
    }
    for (int n : treeRankCounts) {
        SimWorld world(n, 3, 8, 64, true);
        for (size_t count : counts) {
            testAllReduce<int64_t>(&world, count, false, pennyAlgoTree);
            testAllReduce<int64_t>(&world, count, true, pennyAlgoRing);
            testAllReduce<int64_t>(&world, count, true, pennyAlgoTree);
            testAllReduce<int64_t>(&world, count, false, pennyAlgoRing);
        }
    }
    {
        SimWorld world(5, 2, 8, 96, false, 4);
        testAllReduce<float>(&world, 777, false, pennyAlgoTree);
        testAllReduce<double>(&world, 777, true, pennyAlgoTree);
        testAllReduce<int32_t>(&world, 777, false, pennyAlgoTree);
    }
    {
        SimWorld world(4, 2, 8, 512 * 1024);
        testAllReduce<float>(&world, 3000000, true, pennyAlgoTree);
    }
    // ======================== end [2026-12-19] ==============================

    testSlotSizes();
    testAbort();

    if (testFailures == 0) {
        printf("TEST PASS test_device_sim: %d checks\n", testChecks);
        return 0;
    }
    printf("TEST FAIL test_device_sim: %d failed checks of %d\n", testFailures, testChecks);
    return 1;
}
