#include "tree.h"
#include "ring.h"

// ============================================================================
// [2026-12-19] Part 2 (tree), step 1 -- NEW FILE
//   pennyTreeLinks: builds one rank's links in a channel's tree from the
//   channel's ring order (pennyRingOrder), so all ranks agree on the tree.
//   - In each node: binary heap over the node's ring positions; position 0
//     (local rank channelId % localSize) is the node's leader.
//   - Across nodes: binary heap of the leaders, rotated by channelId, so each
//     channel has a different root node and crosses nodes at different GPUs.
//   - Inter-node edges: exactly nNodes - 1, always leader to leader.
// ============================================================================


static void addChild(PennyDevTree* tree, int rank) {
    tree->children[tree->nChildren++] = rank;
}

PennyResult pennyTreeLinks(const std::vector<PennyPeerInfo>& peers, int channelId, int rank,
                           PennyDevTree* tree) {
    if (tree == nullptr || channelId < 0 || peers.empty()) return pennyInvalidArgument;

    // The ring keeps the ranks of a node together and starts each node at the leader
    std::vector<int> order;
    PENNY_CHECK(pennyRingOrder(peers, channelId, &order));

    std::vector<int> nodeOf(peers.size(), -1);
    for (const PennyPeerInfo& peer : peers) {
        if (peer.rank < 0 || peer.rank >= (int)peers.size()) return pennyInvalidArgument;
        nodeOf[peer.rank] = peer.node;
    }

    // The node segments of the ring, in ring order
    std::vector<std::vector<int>> segments;
    for (int r : order) {
        if (segments.empty() || nodeOf[segments.back().front()] != nodeOf[r]) {
            segments.emplace_back();
        }
        segments.back().push_back(r);
    }

    int segment = -1;
    int position = -1;
    for (int s = 0; s < (int)segments.size() && segment < 0; ++s) {
        for (int j = 0; j < (int)segments[s].size(); ++j) {
            if (segments[s][j] == rank) {
                segment = s;
                position = j;
                break;
            }
        }
    }
    if (segment < 0) return pennyInvalidArgument;

    const std::vector<int>& local = segments[segment];
    int nNodes = (int)segments.size();

    tree->parent = -1;
    tree->nChildren = 0;
    for (int k = 0; k < PENNY_TREE_MAX_CHILDREN; ++k) tree->children[k] = -1;

    // In the node
    if (position > 0) tree->parent = local[(position - 1) / 2];
    for (int j = 2 * position + 1; j <= 2 * position + 2; ++j) {
        if (j < (int)local.size()) addChild(tree, local[j]);
    }

    // Across nodes, for the leader only
    if (position == 0) {
        int shift = channelId % nNodes;
        int heapIndex = (segment - shift + nNodes) % nNodes;
        if (heapIndex > 0) tree->parent = segments[((heapIndex - 1) / 2 + shift) % nNodes][0];
        for (int h = 2 * heapIndex + 1; h <= 2 * heapIndex + 2; ++h) {
            if (h < nNodes) addChild(tree, segments[(h + shift) % nNodes][0]);
        }
    }
    return pennySuccess;
}
// ======================== end [2026-12-19] ==================================
