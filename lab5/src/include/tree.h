#pragma once

// ============================================================================
// [2026-12-19] Part 2 (tree), step 1 -- NEW FILE
//   Declares pennyTreeLinks, which computes one rank's parent and children in
//   a channel's two-level tree. Implemented in src/graph/tree.cc, tested by
//   tests/test_tree.cc.
// ============================================================================

#include "clusterInfo.h"
#include "device.h"
#include "pennyResult.h"
#include <vector>

// The tree of one channel, from the point of view of `rank`.
// The tree has two levels and is built on the ring of the channel (pennyRingOrder):
//   * in each node, a binary heap over the node's positions in the ring. Position 0,
//     local rank channelId % localSize, is the leader of the node for this channel.
//   * across nodes, a binary heap of the leaders, rotated by channelId so that each
//     channel has a different root node.
// Local children come before the children in other nodes.
PennyResult pennyTreeLinks(const std::vector<PennyPeerInfo>& peers, int channelId, int rank,
                           PennyDevTree* tree);
// ======================== end [2026-12-19] ==================================
