import numpy as np
import h5py 
from sklearn.neighbors import NearestNeighbors
from rite_weight.clustering_utils import RandomClustering
import rite_weight.transition_matrix_utils as tm
from rite_weight.reweighting_utils import reweights_calculate

class rite_weight_model:
    def __init__(self, config, knn_k=10, build_knn=False, dedup_rtol=1e-3):
        # Load input arrays and other parameters
        self.trans_from_feat = np.load(config['trans_from_Rfeat_path'])
        self.trans_to_feat = np.load(config['trans_to_Rfeat_path'])
        self.thero_weight_ref = 0.0  #Change to very small value bcz of which NAN could be there in Tmatrix
        
        # De-duplicate near-identical start features to form the cluster-center pool.
        # A fixed absolute quantum (np.round(..., decimals=3)) is a fine mesh for cossin in
        # [-1, 1] but arbitrary for tICA coordinates, whose scale (unit-variance vs
        # commute/kinetic-map) shifts the effective mesh by orders of magnitude. Use a
        # per-dimension RELATIVE quantum q*sigma_d instead: scale-invariant, near-identical
        # to the old 1e-3 on cossin (sigma~0.7 -> quantum~7e-4), and correct for any tICA
        # scaling without re-tuning. Byte-identical split children collapse at any quantum;
        # the relative mesh only affects the near-duplicate threshold for distinct-but-close
        # starts, which is exactly where scale matters.
        self.dedup_rtol = dedup_rtol
        sigma = self.trans_from_feat.std(axis=0)
        sigma = np.where(sigma > 0, sigma, 1.0)          # guard constant/zero-spread dims
        quantum = dedup_rtol * sigma
        trans_from_feat_rounded = np.round(self.trans_from_feat / quantum) * quantum
        # Extract unique rows and their indices
        unique_rows, unique_indices = np.unique(trans_from_feat_rounded, axis=0, return_index=True)
        # Store for use in other methods
        self.ref_segs_feat = unique_rows
        self.ref_segs_indices = unique_indices
        # Visibility: print the collapse ratio so an over-merge is obvious.
        print(
            f"[rite_weight] dedup rtol={dedup_rtol}: {len(unique_rows)}/"
            f"{len(self.trans_from_feat)} unique starts "
            f"(collapse ratio {len(unique_rows) / len(self.trans_from_feat):.4f})"
        )
        
        # Build nearest-neighbor graph once -- ONLY when kNN smoothing will actually be
        # used (smoothing_factor_nn > 0). The fit + full N-point kneighbors query is the
        # dominant construction cost and stores an (N, knn_k) index array held for the
        # object's lifetime; on the beta=0 path (the default) that graph is built and never
        # read, so skipping it avoids pure waste at large N.
        self.knn_k = knn_k
        if build_knn:
            self.nn = NearestNeighbors(n_neighbors=knn_k + 1, metric="euclidean")
            self.nn.fit(self.trans_from_feat)

            # Excludes self as first neighbor
            distances, indices = self.nn.kneighbors(self.trans_from_feat)
            #self.knn_distances = distances[:, 1:]
            self.knn_indices = indices[:, 1:]
        else:
            self.nn = None
            self.knn_indices = None
    
        
    def rite_weight_iter(self,weights_started,clusters,total_iterations,weightout_fq,output_file='Reweights',learning_rate=1,smoothing_factor=0.0,smoothing_factor_nn=0.00,seed=42, save_last=10):
        self.total_clusters = clusters
        self.clusterer = RandomClustering(self.trans_from_feat,self.trans_to_feat,self.total_clusters,seed)
        
        total_segs = len(self.trans_from_feat)
        h5file = h5py.File(output_file + ".h5", "w")

        weights_history = h5file.create_dataset(
            "weights_history",
            shape=(total_iterations//weightout_fq, total_segs),
            dtype=np.float32,
            chunks=(1, total_segs),
            compression="gzip"
        )
        
        h5file.attrs["clusters"] = clusters
        h5file.attrs["total_iterations"] = total_iterations
        h5file.attrs["learning_rate"] = learning_rate
        h5file.attrs["seed"] = seed  
        h5file.attrs["weightout_fq"] = weightout_fq
        h5file.attrs["smoothing_factor"] = smoothing_factor
        h5file.attrs["smoothing_factor_nn"] = smoothing_factor_nn
        
        neg_event_counter = 0  # <-- counter
        max_neg_events = 10
        weights_in = weights_started
        last_save_idx = -1
        broke_early_at = None  # truncation guard: iteration at which the loop broke early
        max_pSS_redraws = 5000  # bounded retry cap for the pSS<=0 rejection loop
        pSS_redraws_per_iter = []  # draws needed per iteration (coverage diagnostic)
        for reweight_iteration in range(total_iterations):
            pSS_min = 0.0
            n_draws = 0
            while pSS_min <= 0:
                if n_draws >= max_pSS_redraws:
                    raise RuntimeError(
                        f"pSS<=0 rejection loop exceeded {max_pSS_redraws} redraws at "
                        f"iteration {reweight_iteration}: no random clustering yielded an "
                        f"all-positive steady state. The pooled data is likely disconnected "
                        f"across a barrier (poorly-connected subsample?)."
                    )
                trans_index_pair = self.clusterer.get_random_clusters_cdist(self.ref_segs_feat)
                Tmatrix = tm.get_Tmatrix(weights_in,trans_index_pair)
                pSS = tm.get_steady_state(Tmatrix)
                pSS_min = np.min(pSS)
                n_draws += 1
            pSS_redraws_per_iter.append(n_draws)
            # Reweight traj 
            weights_out = reweights_calculate(weights_in,trans_index_pair,pSS,learning_rate,smoothing_factor) 
            weights_out = self.smooth_weights_knn(weights_out,smoothing_factor_nn)
            weights_in = weights_out 
            
            if ( ((reweight_iteration%weightout_fq)==0) ):
                save_idx=reweight_iteration // weightout_fq
                weights_history[save_idx, :] = weights_out.astype(np.float32)

                if save_idx % 10 == 0:
                    h5file.flush()
            
                print(reweight_iteration)
                last_save_idx = save_idx
            #Remove low weights Ref Seg 
            neg_weight_seg = np.where(weights_in[:]<= self.thero_weight_ref)    
            if (len(neg_weight_seg[0]) > 0):
                neg_event_counter += 1
                print(
                    f'found negative weights '
                    f'({neg_event_counter}/{max_neg_events})'
                )
                if neg_event_counter >= max_neg_events:
                    print(
                        'Too many negative-weight events — '
                        'breaking out of reweighting loop.'
                    )
                    broke_early_at = reweight_iteration
                    break
                neg_weight_seg_array = np.array(neg_weight_seg[0])
                for i_to_remove in range(len(neg_weight_seg_array)):
                    ref_to_remove_indices = None
                    ref_to_remove_indices = np.where(self.ref_segs_indices==neg_weight_seg_array[i_to_remove])
                    self.ref_segs_indices = np.delete(self.ref_segs_indices, ref_to_remove_indices[0], axis=0)
                    self.ref_segs_feat = np.delete(self.ref_segs_feat, ref_to_remove_indices[0], axis=0)
        
        h5file.flush()
        
        # ---- truncation guard --------------------------------------------------------
        # If the loop broke early (too many negative-weight events), the saved tail is a
        # burn-in transient, NOT a converged average. Record it and name the average file
        # so a truncated run can never masquerade as a converged one.
        truncated = broke_early_at is not None
        h5file.attrs["truncated"] = truncated
        if truncated:
            h5file.attrs["broke_at_iter"] = broke_early_at
            print(
                f'WARNING: reweighting loop truncated at iteration {broke_early_at} of '
                f'{total_iterations}; the averaging window is NOT a converged tail.'
            )

        # ---- pSS redraw-frequency diagnostic (local) --------------------------------
        # How often the pSS<=0 rejection loop had to redraw. On a well-connected corpus
        # every iteration succeeds on the first draw (n_draws==1); a high redraw rate is a
        # coverage signal that the pool is barely connected across a barrier.
        if pSS_redraws_per_iter:
            _rd = np.asarray(pSS_redraws_per_iter)
            h5file.attrs["pSS_max_draws"] = int(_rd.max())
            h5file.attrs["pSS_mean_draws"] = float(_rd.mean())
            h5file.attrs["pSS_iters_needing_redraw"] = int((_rd > 1).sum())
            h5file.attrs["pSS_redraw_cap"] = max_pSS_redraws
            print(
                f"[rite_weight] pSS draws/iter: max={int(_rd.max())} "
                f"mean={_rd.mean():.3f} "
                f"iters_needing_redraw={int((_rd > 1).sum())}/{len(_rd)} "
                f"(cap {max_pSS_redraws})"
            )

        # ---- compute average of last save_last saved iterations ----
        
        if last_save_idx >= 0:

            num_saved = last_save_idx + 1
            n_avg = min(save_last, num_saved)
        
            start_idx = num_saved - n_avg
        
            avg_weights = (
                weights_history[start_idx:num_saved]
                .mean(axis=0)
                .astype(np.float32)
            )
        
            avg_suffix = "_avg_last_TRUNCATED.npy" if truncated else "_avg_last.npy"
            np.save(output_file + avg_suffix, avg_weights)
        
        h5file.close()
        
    def smooth_weights_knn(self, weights, smoothing_factor_nn=0.01):

        if smoothing_factor_nn <= 0:
            return weights

        # Consistency check: smoothing was requested (beta > 0) but the kNN graph was not
        # built at construction (build_knn=False). Fail loudly rather than silently
        # smoothing against an absent/stale graph -- keeps the build-time and run-time
        # switches consistent so an impossible state cannot pass silently.
        if self.knn_indices is None:
            raise RuntimeError(
                "smooth_weights_knn called with smoothing_factor_nn > 0 but the kNN graph "
                "was not built (build_knn=False). Construct rite_weight_model(..., "
                "build_knn=True) to enable kNN smoothing."
            )

        neighbor_avg = np.mean(weights[self.knn_indices], axis=1)

        smoothed = (1.0 - smoothing_factor_nn) * weights + smoothing_factor_nn * neighbor_avg

        # clip tiny negatives from numerical noise
        smoothed = np.clip(smoothed, 0.0, None)

        # renormalize
        total = smoothed.sum()
        
        smoothed /= total
        
        return smoothed      
