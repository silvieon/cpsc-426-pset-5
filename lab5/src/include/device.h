#pragma once

// All the structures that a kernel can see

#include <cstdint>

struct PennyDevConn {
    char* slots;
    volatile uint64_t* head;
    volatile uint64_t* tail;
    volatile uint32_t* sizes;  // bytes of data in each slot. Null: the transport does not use it
    uint64_t step;
};

struct PennyDevPeer {
    PennyDevConn send;
    PennyDevConn recv;
};

struct PennyDevRing {
    int prev;
    int next;
    int index;  // position of this rank in the ring
};

// ============================================================================
// [2026-12-19] Part 2 (tree), step 1 -- ADDED
//   PENNY_TREE_MAX_CHILDREN: the most children one rank can have (2 in its
//   node + 2 leaders of other nodes). Also bounds PennyPrims' connection lists.
//   PennyDevTree: one rank's links in a channel's tree (parent, children),
//   as world ranks. Filled by pennyTreeLinks (src/graph/tree.cc). Not yet
//   part of PennyDevChannel -- that is step 3.
// ============================================================================
// A rank has at most 2 children in its node and, as the leader of its node,
// at most 2 more children that lead other nodes
#define PENNY_TREE_MAX_CHILDREN 4

// The tree of one channel, as ranks
struct PennyDevTree {
    int parent;  // -1: this rank is the root
    int nChildren;
    int children[PENNY_TREE_MAX_CHILDREN];
};
// ======================== end [2026-12-19] ==================================

struct PennyDevChannel {
    PennyDevPeer** peers;  // one entry for each rank. Null: no connection.
    PennyDevRing ring;
    // ========================================================================
    // [2026-12-19] Part 2 (tree), step 3 -- ADDED: the channel's tree links
    // ========================================================================
    PennyDevTree tree;
    // ======================== end [2026-12-19] ==============================
};

enum PennyDataType { pennyFloat32 = 0, pennyFloat64, pennyInt32, pennyInt64 };

// ============================================================================
// [2026-12-19] Part 2 (tree), step 3 -- CHANGED: added pennyAlgoTree = 1
//   (the tests select the second algorithm with --algo 1)
// ============================================================================
enum PennyAlgorithm { pennyAlgoRing = 0, pennyAlgoTree = 1 };
// ======================== end [2026-12-19] ==================================

struct PennyDevWork {
    int algorithm;  // a PennyAlgorithm
    const void* input;
    void* output;
    uint64_t count;  // elements from each rank
};

struct PennyDevComm {
    int rank;
    int nRanks;

    int nSlots;
    int slotBytes;

    int nChannels;
    PennyDevChannel* channels;

    volatile uint32_t* abortFlag;
};
