#pragma once

// Flow control and primitives
// Ifdefs allow for compiling for the host for testing

#include "device.h"
#include <cstdint>

#ifdef __CUDACC__
#define PENNY_DEVICE __device__ __forceinline__
#else
#include <atomic>
#include <thread>
#define PENNY_DEVICE inline
#endif

#ifndef __CUDACC__
// Host only: the simulation test supplies the barrier of the block for each thread
inline thread_local void (*pennyHostBarrier)(void*) = nullptr;
inline thread_local void* pennyHostBarrierArg = nullptr;
#endif

// Synchronize threads
PENNY_DEVICE void pennyBarrier() {
#ifdef __CUDACC__
    __syncthreads();
#else
    if (pennyHostBarrier != nullptr) pennyHostBarrier(pennyHostBarrierArg);
#endif
}

// Memory operations before the fence are ordered before memory operations after it,
// for all observers of the node
PENNY_DEVICE void pennyFence() {
#ifdef __CUDACC__
    __threadfence_system();
#else
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
}

// Yield the thread so that CPU can operate for many gpu cores when testing
PENNY_DEVICE void pennyPause() {
#ifndef __CUDACC__
    std::this_thread::yield();
#endif
}

// ============================================================================
// [2026-12-19] Part 2 (tree), step 2 -- CHANGED (PennyPrims, up to genericOp)
//   PennyPrims went from one recv and one send connection to lists of up to
//   PENNY_PRIMS_MAX_CONNS (4) of each, so a tree rank can talk to all of its
//   children in one step.
//   - Fields: recvConn/sendConn/recvStep/sendStep -> recvConns[]/sendConns[]/
//     recvSteps[]/sendSteps[] with nRecv/nSend (one step counter per conn).
//   - init(): now takes the peer lists (recvPeers, sendPeers) instead of
//     reading ring.prev/next itself; aborts if any listed conn is missing.
//   - finish(): writes back every connection's step counter.
//   - recvSlot(k)/sendSlot(k): take the connection index.
//   - keepWaiting(): NEW helper for the abort check in the wait loops.
//   - waitPeer(): waits on every listed conn (1A logic per conn, unchanged).
//   - postPeer(): writes sizes[] and advances the counter on every conn.
//   - genericOp(): sums all recv slots (+ input), copies to every send slot.
//     An empty list means that side is skipped.
//   The ring passes 1-element lists, so its behaviour is unchanged; the five
//   primitives below this block are the original (1B) code.
// ============================================================================
// The most connections in each direction that one PennyPrims drives: a tree rank sends
// to (or receives from) all of its children
#define PENNY_PRIMS_MAX_CONNS PENNY_TREE_MAX_CHILDREN

// Working state of a thread for a single operation.
// A step receives from all of the recv connections and sends to all of the send connections.
// The ring has one of each. An empty list is always ready: a step then only uses the other side.
template <typename T>
struct PennyPrims {
    int tid;
    int nThreads;
    int nSlots;
    int slotBytes;

    int nRecv;
    int nSend;
    PennyDevConn* recvConns[PENNY_PRIMS_MAX_CONNS];
    PennyDevConn* sendConns[PENNY_PRIMS_MAX_CONNS];
    uint64_t recvSteps[PENNY_PRIMS_MAX_CONNS];  // slots read, for each recv connection
    uint64_t sendSteps[PENNY_PRIMS_MAX_CONNS];  // slots written, for each send connection

    volatile uint32_t* abortFlag;
    int* aborted;                  // set by thread 0, read by all threads of the block

    const T* input;
    T* output;

    // recvPeers and sendPeers are ranks. Each must have a connection on this channel.
    PENNY_DEVICE void init(PennyDevComm* comm, int channelId, int threadId, int threadCount,
                           int* abortedShared, const T* in, T* out, const int* recvPeers,
                           int nRecvPeers, const int* sendPeers, int nSendPeers) {
        tid = threadId;
        nThreads = threadCount;
        nSlots = comm->nSlots;
        slotBytes = comm->slotBytes;
        abortFlag = comm->abortFlag;
        aborted = abortedShared;
        input = in;
        output = out;

        bool ok = nRecvPeers >= 0 && nRecvPeers <= PENNY_PRIMS_MAX_CONNS && nSendPeers >= 0 &&
                  nSendPeers <= PENNY_PRIMS_MAX_CONNS;
        nRecv = ok ? nRecvPeers : 0;
        nSend = ok ? nSendPeers : 0;

        PennyDevChannel* channel = &comm->channels[channelId];
        for (int k = 0; k < nRecv; ++k) {
            PennyDevPeer* peer = channel->peers[recvPeers[k]];
            recvConns[k] = (peer != nullptr) ? &peer->recv : nullptr;
            ok = ok && recvConns[k] != nullptr && recvConns[k]->slots != nullptr;
        }
        for (int k = 0; k < nSend; ++k) {
            PennyDevPeer* peer = channel->peers[sendPeers[k]];
            sendConns[k] = (peer != nullptr) ? &peer->send : nullptr;
            ok = ok && sendConns[k] != nullptr && sendConns[k]->slots != nullptr;
        }

        if (!ok) {
            if (tid == 0) *aborted = 1;
            nRecv = 0;
            nSend = 0;
        }
        for (int k = 0; k < nRecv; ++k) recvSteps[k] = recvConns[k]->step;
        for (int k = 0; k < nSend; ++k) sendSteps[k] = sendConns[k]->step;
        pennyBarrier();
    }

    PENNY_DEVICE void finish() {
        pennyBarrier();
        if (tid == 0 && *aborted == 0) {
            for (int k = 0; k < nRecv; ++k) recvConns[k]->step = recvSteps[k];
            for (int k = 0; k < nSend; ++k) sendConns[k]->step = sendSteps[k];
        }
    }

    PENNY_DEVICE int slotElems() const { return slotBytes / (int)sizeof(T); }

    PENNY_DEVICE T* recvSlot(int k) const {
        return (T*)(recvConns[k]->slots +
                    (recvSteps[k] % (uint64_t)nSlots) * (uint64_t)slotBytes);
    }

    PENNY_DEVICE T* sendSlot(int k) const {
        return (T*)(sendConns[k]->slots +
                    (sendSteps[k] % (uint64_t)nSlots) * (uint64_t)slotBytes);
    }

    // True until the abort flag is set. Sets `aborted` for the block then.
    PENNY_DEVICE bool keepWaiting() {
        if (*abortFlag) {
            *aborted = 1;
            return false;
        }
        pennyPause();
        return true;
    }

    // Waits until the peers are ready for this step: data to receive, space to send
    PENNY_DEVICE void waitPeer(bool useRecv, bool useSend) {
        // finish block's prev reads of shared abort state
        pennyBarrier();
        if (tid == 0 && !*aborted) {
            // The counters only grow, so the connections can be waited for one at a time
            bool waiting = true;
            for (int k = 0; waiting && useRecv && k < nRecv; ++k) {
                while (*recvConns[k]->tail <= recvSteps[k]) {
                    if (!(waiting = keepWaiting())) break;
                }
            }
            for (int k = 0; waiting && useSend && k < nSend; ++k) {
                while (sendSteps[k] >= *sendConns[k]->head + nSlots) {
                    if (!(waiting = keepWaiting())) break;
                }
            }
            // order counter reads before the block accesses the slots
            pennyFence();
        }
        pennyBarrier();
    }

    // Publishes this step to the peers. Call it when all threads have completed the step
    PENNY_DEVICE void postPeer(bool useRecv, bool useSend, int64_t count) {
        if (*aborted) return;
        if (tid == 0 && useSend) {
            for (int k = 0; k < nSend; ++k) {
                if (sendConns[k]->sizes != nullptr) {
                    sendConns[k]->sizes[sendSteps[k] % nSlots] = (uint32_t)(count * sizeof(T));
                }
            }
        }

        // all slot reads and writes have to finish before any counter advances
        pennyFence();
        pennyBarrier();
        if (useRecv) {
            for (int k = 0; k < nRecv; ++k) {
                ++recvSteps[k];
                if (tid == 0) *recvConns[k]->head = recvSteps[k];
            }
        }
        if (useSend) {
            for (int k = 0; k < nSend; ++k) {
                ++sendSteps[k];
                if (tid == 0) *sendConns[k]->tail = sendSteps[k];
            }
        }
    }

    // One step. A step with count 0 does the flow control only: all ranks must do the
    // same number of steps.
    // The value of an element is the sum of the recv slots, plus the input with useInput
    // (the input alone if there is nothing to receive). It goes to the output with
    // useOutput and to every send slot with useSend.
    PENNY_DEVICE void genericOp(bool useRecv, bool useSend, bool useInput, bool useOutput,
                                int64_t inOffset, int64_t outOffset, int64_t count) {
        waitPeer(useRecv, useSend);
        if (*aborted) return;

        const int recvCount = useRecv ? nRecv : 0;
        const int sendCount = useSend ? nSend : 0;
        const T* src0 = recvCount > 0 ? recvSlot(0) : nullptr;
        T* dst0 = sendCount > 0 ? sendSlot(0) : nullptr;

        for (int64_t i = tid; i < count; i += nThreads) {
            T value;
            if (recvCount > 0) {
                value = src0[i];
                for (int k = 1; k < recvCount; ++k) value += recvSlot(k)[i];
                if (useInput) value += input[inOffset + i];
            } else {
                value = useInput ? input[inOffset + i] : (T)0;
            }
            if (useOutput) output[outOffset + i] = value;
            if (sendCount > 0) {
                dst0[i] = value;
                for (int k = 1; k < sendCount; ++k) sendSlot(k)[i] = value;
            }
        }

        postPeer(useRecv, useSend, count);
    }

    // ======================== end [2026-12-19] ===============================

    PENNY_DEVICE void send(int64_t inOffset, int64_t count) {
        // Your code here (1B).
        genericOp(false, true, true, false, inOffset, 0, count);
    }

    PENNY_DEVICE void recv(int64_t outOffset, int64_t count) {
        // Your code here (1B).s
        genericOp(true, false, false, true, 0, outOffset, count);
    }

    PENNY_DEVICE void recvReduceSend(int64_t inOffset, int64_t count) {
        // Your code here (1B).
        genericOp(true, true, true, false, inOffset, 0, count);
    }

    PENNY_DEVICE void recvReduceCopySend(int64_t inOffset, int64_t outOffset, int64_t count) {
        // Your code here (1B).
        genericOp(true, true, true, true, inOffset, outOffset, count);
    }

    PENNY_DEVICE void recvCopySend(int64_t outOffset, int64_t count) {
        // Your code here (1B).
        genericOp(true, true, false, true, 0, outOffset, count);
    }

    // ========================================================================
    // [2026-12-19] Part 2 (tree), step 4 -- ADDED: recvReduceCopy
    //   Receive (from every recv connection), add the input, write the output,
    //   send nothing. The tree root uses it at the top of the up phase.
    // ========================================================================
    PENNY_DEVICE void recvReduceCopy(int64_t inOffset, int64_t outOffset, int64_t count) {
        genericOp(true, false, true, true, inOffset, outOffset, count);
    }
    // ======================== end [2026-12-19] ==============================
};
