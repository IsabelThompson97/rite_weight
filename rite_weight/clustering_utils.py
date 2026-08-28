import numpy as np
from scipy.spatial import distance

class RandomClustering:
    def __init__(self, trans_from_feat, trans_to_feat, total_clusters,seed=42):
        self.trans_from_feat = trans_from_feat
        self.trans_to_feat = trans_to_feat
        self.total_clusters = total_clusters
        self.rng = np.random.default_rng(seed)

    def get_random_clusters_cdist(self, ref_segs_feat):
        n_ref = ref_segs_feat.shape[0]
        if n_ref < self.total_clusters:
            raise ValueError(
                "only %d reference segments available but %d cluster centres were "
                "requested. Lower `clusters`, or supply more segments."
                % (n_ref, self.total_clusters))
        idx = self.rng.choice(ref_segs_feat.shape[0], size=self.total_clusters, replace=False)
        cc_feats = ref_segs_feat[idx]
        trans_from_dis_array = distance.cdist(self.trans_from_feat, cc_feats, 'euclidean')
        trans_to_dis_array = distance.cdist(self.trans_to_feat, cc_feats, 'euclidean')

        trans_from_index = np.argmin(trans_from_dis_array,axis=1)
        trans_to_index = np.argmin(trans_to_dis_array,axis=1)
        trans_pair = np.column_stack((trans_from_index,trans_to_index))
        
        return trans_pair


# -- rate / non-equilibrium extension ------------------------------------
class SourceSinkRandomClustering(RandomClustering):
    """Random clustering with explicit source and sink macrostates.

    Differs from the RandomClustering it inherits from: only the
    intermediate region is Voronoi-discretized; source and sink are appended
    as two coarse states (max_cluster + 1, max_cluster + 2, so sink is last);
    and a recycling boundary condition redirects every pair leaving the sink
    back to the source, making the stationary distribution a source -> sink
    non-equilibrium steady state.
    """

    def __init__(self, trans_from_feat, trans_to_feat, total_clusters, seed=42,
                 seg_from_source=None, seg_to_source=None,
                 seg_from_sink=None, seg_to_sink=None,
                 seg_from_inter=None, seg_to_inter=None,
                 validate=True):
        super().__init__(trans_from_feat, trans_to_feat, total_clusters, seed)

        states = dict(seg_from_source=seg_from_source, seg_to_source=seg_to_source,
                      seg_from_sink=seg_from_sink, seg_to_sink=seg_to_sink,
                      seg_from_inter=seg_from_inter, seg_to_inter=seg_to_inter)
        missing = sorted(k for k, v in states.items() if v is None)
        if missing:
            raise ValueError("SourceSinkRandomClustering requires %s"
                             % ", ".join(missing))
        for k, v in states.items():
            setattr(self, k, np.asarray(v).ravel().astype(np.int64))

        self.validate = validate

        # Filled in by get_random_clusters_cdist_sourcesink
        self.source_index = None
        self.sink_index = None

        # Pre-slice the features that actually get discretized
        self._from_inter_feat = self.trans_from_feat[self.seg_from_inter]
        self._to_inter_feat = self.trans_to_feat[self.seg_to_inter]

    def get_random_clusters_cdist_sourcesink(self, ref_segs_feat):
        """Transition pairs with macrostates and the recycling boundary.

        Returns an (n_segs, 2) array: start state, end state.
        """
        n_ref = ref_segs_feat.shape[0]
        if n_ref < self.total_clusters:
            raise ValueError(
                "only %d reference segments available but %d cluster centres were "
                "requested. Lower `clusters`, or check that the intermediate "
                "region has enough distinct segments."
                % (n_ref, self.total_clusters))

        idx = self.rng.choice(n_ref, size=self.total_clusters, replace=False)
        cc_feats = ref_segs_feat[idx]

        # Voronoi assignment of the intermediate region only
        trans_from_dis_array = distance.cdist(self._from_inter_feat, cc_feats, 'euclidean')
        trans_to_dis_array = distance.cdist(self._to_inter_feat, cc_feats, 'euclidean')

        trans_pair = np.full((len(self.trans_from_feat), 2), -1, dtype=np.int64)
        trans_pair[self.seg_from_inter, 0] = np.argmin(trans_from_dis_array, axis=1)
        trans_pair[self.seg_to_inter, 1] = np.argmin(trans_to_dis_array, axis=1)

        # Append the two coarse-grained macrostates
        max_cluster = np.max(trans_pair)
        source_index = max_cluster + 1
        sink_index = max_cluster + 2

        trans_pair[self.seg_from_source, 0] = source_index
        trans_pair[self.seg_to_source, 1] = source_index
        trans_pair[self.seg_from_sink, 0] = sink_index
        trans_pair[self.seg_to_sink, 1] = sink_index

        # Recycling boundary condition: sink -> source
        trans_pair[self.seg_from_sink, 1] = source_index

        if self.validate:
            unassigned = np.flatnonzero((trans_pair[:, 0] < 0) | (trans_pair[:, 1] < 0))
            if unassigned.size:
                raise ValueError(
                    "%d segments were assigned to no region (e.g. indices %r). "
                    "The source, sink and intermediate index sets must "
                    "partition every segment."
                    % (unassigned.size, unassigned[:5].tolist()))

        self.source_index = source_index
        self.sink_index = sink_index
        return trans_pair


        