"""Modular system on DIHARD-III: ECAPA-TDNN embeddings and SC-pNA clustering.

Clustering functions are adapted from SpeechBrain.
Usage: python diarization/diarize_dihard3_scpna.py [dev|eval]
"""
import numpy as np
import sklearn
import scipy
from sklearn.cluster._kmeans import k_means
from sklearn.decomposition import PCA
from sklearn.cluster import MeanShift, KMeans, MiniBatchKMeans
from sklearn.preprocessing import normalize
from sklearn.mixture import GaussianMixture
import sys
from pathlib import Path
import torch
import torchaudio
import speechbrain
from speechbrain.inference.speaker import EncoderClassifier

# --------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------
SPLIT = sys.argv[1] if len(sys.argv) > 1 else "dev"
if SPLIT not in ("dev", "eval"):
    raise ValueError(f"SPLIT must be 'dev' or 'eval', got {SPLIT!r}")
print("SPLIT =", SPLIT)

ROOT = Path("/home/nikhil/Documents/speechbrain/recipes/AMI/Diarization/projects/causal_analysis")
VAD_RTTM_DIR = ROOT / f"pyannote_vad_dihard3_uem_trimmed_{SPLIT}_rttm"
AUDIO_DIR    = ROOT / f"uem_trimmed/{SPLIT}/flac"
OUTPUT_DIR   = ROOT / ("pyannote_vad_dihard3_uem_trimmed_sys_rttm" + ("_eval" if SPLIT == "eval" else ""))
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

AUDIO_EXT = ".flac"

max_subseg_dur = 3.0
overlap = 1.5
SAMPLERATE = 16000

max_num_spkrs = 10
min_num_spkrs = 1

# Load the embedding model once
classifier = EncoderClassifier.from_hparams(source="speechbrain/spkrec-ecapa-voxceleb")


# --------------------------------------------------------------------
# Clustering functions (adapted from SpeechBrain)
# --------------------------------------------------------------------
def merge_rttm_intervals(rttm_segs):
    """Merge overlapping segments."""
    rttm_segs.sort(key=lambda x: float(x[3]))

    merged_segs = [rttm_segs[0]]
    strt = float(rttm_segs[0][3])
    end = float(rttm_segs[0][3]) + float(rttm_segs[0][4])

    for row in rttm_segs[1:]:
        s = float(row[3])
        e = float(row[3]) + float(row[4])

        if is_overlapped(end, s):
            end = max(end, e)
            merged_segs[-1][3] = str(round(strt, 4))
            merged_segs[-1][4] = str(round((end - strt), 4))
            merged_segs[-1][7] = "overlap"
        else:
            strt = s
            end = e
            merged_segs.append(row)

    return merged_segs


def is_overlapped(end1, start2):
    """True if two segments overlap."""
    if start2 > end1:
        return False
    else:
        return True


def get_subsegments(merged_segs, max_subseg_dur=3.0, overlap=1.5):
    """Cut long segments into sub-segments."""
    shift = max_subseg_dur - overlap
    subsegments = []

    for row in merged_segs:
        seg_dur = float(row[4])
        rec_id = row[1]

        if seg_dur > max_subseg_dur:
            num_subsegs = int(seg_dur / shift)
            seg_start = float(row[3])
            seg_end = seg_start + seg_dur

            for i in range(num_subsegs):
                subseg_start = seg_start + i * shift
                subseg_end = min(subseg_start + max_subseg_dur - 0.01, seg_end)
                subseg_dur = subseg_end - subseg_start

                new_row = [
                    "SPEAKER",
                    rec_id,
                    "1",
                    str(round(float(subseg_start), 4)),
                    str(round(float(subseg_dur), 4)),
                    "<NA>",
                    "<NA>",
                    row[7],
                    "<NA>",
                    "<NA>",
                ]

                subsegments.append(new_row)

                if subseg_end >= seg_end:
                    break
        else:
            subsegments.append(row)

    return subsegments


def get_sim_mat(X):
    """Cosine similarity matrix."""
    M = sklearn.metrics.pairwise.cosine_similarity(X, X)
    return M


def p_pruning(A, pval):
    """Keep only the most similar values of each row."""
    n_elems = int((1 - pval) * A.shape[0])

    for i in range(A.shape[0]):
        low_indexes = np.argsort(A[i, :])
        low_indexes = low_indexes[0:n_elems]
        A[i, low_indexes] = 0

    return A


def get_laplacian(M):
    """Unnormalized graph Laplacian."""
    M[np.diag_indices(M.shape[0])] = 0
    D = np.sum(np.abs(M), axis=1)
    D = np.diag(D)
    L = D - M
    return L


def getEigenGaps(eig_vals):
    """Gaps between consecutive eigenvalues."""
    eig_vals_gap_list = []
    for i in range(len(eig_vals) - 1):
        gap = float(eig_vals[i + 1]) - float(eig_vals[i])
        eig_vals_gap_list.append(gap)

    return eig_vals_gap_list


def get_spec_embs(L, k_oracle=None):
    """Spectral embeddings and number of speakers from the largest eigengap."""
    lambdas, eig_vecs = scipy.linalg.eigh(L)

    if k_oracle is not None:
        num_of_spk = k_oracle
    else:
        lambda_gap_list = getEigenGaps(lambdas[1:max_num_spkrs])

        num_of_spk = (
            np.argmax(
                lambda_gap_list[
                    : min(max_num_spkrs, len(lambda_gap_list))
                ]
            )
            if lambda_gap_list
            else 0
        ) + 2

        if num_of_spk < min_num_spkrs:
            num_of_spk = min_num_spkrs

    emb = eig_vecs[:, 0:num_of_spk]

    return emb, num_of_spk


def cluster_embs(emb, k):
    """k-means on the spectral embeddings."""
    _, labels, _ = k_means(emb, k, n_init='auto', random_state=1234)

    return labels

def SC_pNA(affinity_matrix, p=0.20):
    """Pruning threshold of each row (SC-pNA)."""
    n = len(affinity_matrix)
    thresholds = []
    top_40_scores = []
    single_clusters = 0

    # Iterate over each row of the affinity matrix
    for i in range(n):

        # Extract all elements in the row, excluding the diagonal element
        row_elements = np.concatenate((affinity_matrix[i][:i], affinity_matrix[i][i+1:]))

        """ row_elemenrs is an ndarray"""
        # Reshape row elements into a 2D array for clustering
        row_elements_reshaped = np.atleast_2d(row_elements).T

        # Perform k-means clustering with 2 clusters
        kmeans = KMeans(n_clusters=2, random_state=0, n_init="auto").fit(row_elements_reshaped)
        labels = kmeans.labels_

        # Identify cluster centers
        cluster_centers = kmeans.cluster_centers_

        # Determine which cluster has higher and lower center
        if cluster_centers[0] > cluster_centers[1]:
            C_label, I_label = 0, 1  # 0th cluster is the higher cluster
        else:
            C_label, I_label = 1, 0  # 1st cluster is the higher cluster

        # Retrieve elements belonging to the higher cluster (C_label)
        C_elements = row_elements[labels == C_label]
        """ C_elements is an ndarray"""

        # Sort the C_elements in decreasing order
        sorted_C_elements = np.sort(C_elements)[::-1]

        if len(C_elements) == 1:
            single_clusters += 1

        # Find the score corresponding to the top p% of sorted elements
        top_40_index = int((len(sorted_C_elements)-1) * p)  # Find index of the top p%
        top_40_score = sorted_C_elements[top_40_index]  # Score at the p% mark

        top_40_scores.append(top_40_score)

        # Retrieve elements belonging to the lower cluster (I_label)
        I_elements = row_elements[labels == I_label]

        # Compute means and standard deviations for both clusters
        mu_C = np.mean(C_elements)
        sigma_C = np.std(C_elements)
        mu_I = np.mean(I_elements)
        sigma_I = np.std(I_elements)

        # Calculate the optimal threshold using F-ratio normalization
        threshold = (mu_I * sigma_C + mu_C * sigma_I) / (sigma_I + sigma_C)

        thresholds.append(threshold)
    return top_40_scores

def p_pruning_score_row_wise(A, thresholds):
    """Prune each row with its own threshold."""
    for i in range(len(A)):
        A[i] = np.where(A[i] > thresholds[i], A[i], 0)

    return A

def do_spec_clust_row_wise(X):
    """Spectral clustering with SC-pNA pruning."""
    # Similarity matrix computation
    sim_mat = get_sim_mat(X)

    top_p_scores = SC_pNA(sim_mat, p=0.20) # SC-pNA

    pruned_sim_mat = p_pruning_score_row_wise(sim_mat, top_p_scores) # SC-pNA

    # Symmetrization
    sym_pruned_sim_mat = 0.5 * (pruned_sim_mat + pruned_sim_mat.T)

    # Laplacian calculation
    laplacian = get_laplacian(sym_pruned_sim_mat)

    # Get Spectral Embeddings
    emb, num_of_spk = get_spec_embs(laplacian, k_oracle = None)

    # Perform clustering
    return cluster_embs(emb, num_of_spk)

def do_spec_clust(X, p_val):
    """Spectral clustering with a fixed pruning rate."""
    # Mean-Centering
    sim_mat = get_sim_mat(X)

    # Perform pruning on the similarity matrix
    pruned_sim_mat = p_pruning(sim_mat, p_val)

    # Make the pruned similarity matrix symmetric
    sym_pruned_sim_mat = 0.5 * (pruned_sim_mat + pruned_sim_mat.T)

    # Compute the Laplacian matrix
    laplacian = get_laplacian(sym_pruned_sim_mat)

    # Obtain spectral embeddings and the number of clusters
    emb, num_of_spk = get_spec_embs(laplacian)

    # Cluster the embeddings
    labels = cluster_embs(emb, num_of_spk)

    return labels


def merge_ssegs_same_speaker(lol):
    """Merge neighbouring sub-segments of the same speaker."""
    new_lol = []

    sseg = lol[0]
    flag = False
    for i in range(1, len(lol)):
        next_sseg = lol[i]

        if is_overlapped(sseg[2], next_sseg[1]) and sseg[3] == next_sseg[3]:
            sseg[2] = next_sseg[2]
            if i == len(lol) - 1:
                flag = True
                new_lol.append(sseg)
        else:
            new_lol.append(sseg)
            sseg = next_sseg

    if flag is False:
        new_lol.append(lol[-1])

    return new_lol


def distribute_overlap(lol):
    """Share overlapping speech between neighbouring speakers."""
    new_lol = []
    sseg = lol[0]

    for i in range(1, len(lol)):
        next_sseg = lol[i]

        if is_overlapped(sseg[2], next_sseg[1]):
            overlap_dur = sseg[2] - next_sseg[1]

            sseg[2] = sseg[2] - (overlap_dur / 2.0)
            next_sseg[1] = next_sseg[1] + (overlap_dur / 2.0)

            if len(new_lol) == 0:
                new_lol.append(sseg)
            else:
                if new_lol[-1] != sseg:
                    new_lol.append(sseg)

            sseg = next_sseg

        else:
            if len(new_lol) == 0:
                new_lol.append(sseg)
            else:
                if new_lol[-1] != sseg:
                    new_lol.append(sseg)

            sseg = next_sseg

    new_lol.append(next_sseg)

    return new_lol


def write_rttm(segs_list, out_rttm_file):
    """Write the segments in RTTM format."""
    rttm = []
    rec_id = segs_list[0][0]

    for seg in segs_list:
        new_row = [
            "SPEAKER",
            rec_id,
            "1",
            str(round(seg[1], 4)),
            str(round(seg[2] - seg[1], 4)),
            "<NA>",
            "<NA>",
            seg[3],
            "<NA>",
            "<NA>",
        ]
        rttm.append(new_row)

    with open(out_rttm_file, "w") as f:
        for row in rttm:
            line_str = " ".join(row)
            f.write("%s\n" % line_str)


# --------------------------------------------------------------------
# One recording
# --------------------------------------------------------------------
def process_recording(rec_id, vad_rttm_path, wav_path, out_rttm_path):
    """Diarize one recording."""
    with open(vad_rttm_path, "r") as file:
        all_lines = file.readlines()

    segs_iter = filter(lambda x: x.startswith("SPEAKER " + str(rec_id)), all_lines)
    gt_rttm_segs = [row.split(" ") for row in segs_iter]

    if not gt_rttm_segs:
        print(f"Skipped {rec_id}: no VAD segments found")
        return

    merged_segs = merge_rttm_intervals(gt_rttm_segs)
    subsegs = get_subsegments(merged_segs, max_subseg_dur, overlap)

    json_dict = {}
    subsegment_ids = []
    for row in subsegs:
        strt = str(round(float(row[3]), 4))
        end = str(round((float(row[3]) + float(row[4])), 4))
        subsegment_ID = rec_id + "_" + strt + "_" + end
        dur = row[4]
        start_sample = int(float(strt) * SAMPLERATE)
        end_sample = int(float(end) * SAMPLERATE)

        json_dict[subsegment_ID] = {
            "wav": {
                "file": str(wav_path),
                "duration": float(dur),
                "start": start_sample,
                "stop": end_sample,
            },
        }
        subsegment_ids.append(subsegment_ID)

    signal, fs = torchaudio.load(str(wav_path))

    numpy_arrays_list = []
    total_segments = len(json_dict)
    for index, (subsegment_ID, data) in enumerate(json_dict.items(), start=1):
        wav_data = data["wav"]
        signal_segment = signal[0, wav_data["start"]:wav_data["stop"]]

        embeddings = classifier.encode_batch(signal_segment)
        numpy_array = embeddings.numpy().squeeze(axis=1)
        numpy_arrays_list.append(numpy_array)

    subsegment_embeddings = np.vstack(numpy_arrays_list)

    labels = do_spec_clust_row_wise(subsegment_embeddings)

    lol = []
    for i in range(labels.shape[0]):
        spkr_id = rec_id + "_" + str(labels[i])
        sub_seg = subsegment_ids[i]
        splitted = sub_seg.rsplit("_", 2)
        sseg_start = float(splitted[1])
        sseg_end = float(splitted[2])
        lol.append([rec_id, sseg_start, sseg_end, spkr_id])

    lol.sort(key=lambda x: float(x[1]))
    lol = merge_ssegs_same_speaker(lol)
    lol = distribute_overlap(lol)

    write_rttm(lol, str(out_rttm_path))
    print(f"Done: {rec_id}")


# --------------------------------------------------------------------
# All recordings
# --------------------------------------------------------------------
vad_files = sorted(VAD_RTTM_DIR.glob("*.rttm"))

if not vad_files:
    print(f"No .rttm files found in {VAD_RTTM_DIR} (non-recursive glob) — "
          f"check for subfolder nesting; switch to .rglob('*.rttm') if needed.")

for vad_path in vad_files:
    rec_id = vad_path.stem
    wav_path = AUDIO_DIR / f"{rec_id}{AUDIO_EXT}"
    out_path = OUTPUT_DIR / f"{rec_id}_output.rttm"

    if not wav_path.exists():
        print(f"Skipped {rec_id}: audio file not found at {wav_path}")
        continue

    try:
        process_recording(rec_id, vad_path, wav_path, out_path)
    except Exception as e:
        print(f"Failed on {rec_id}: {e}")

print("Batch diarization complete.")
