// Evergreen CUDA kernels (CUDA 9.0+ / compute_70+) for VAMPIRE v2.
// Compiled dynamically at runtime via NVRTC (preferred) or loaded from prebuilt compute_75 PTX.
// Must strictly preserve bit-for-bit parity with Rust CPU kernels (`dp.rs` and `anno.rs`).

typedef signed char s8;
typedef unsigned char u8;
typedef unsigned short u16;
typedef unsigned int u32;
typedef long long i64;
typedef unsigned long long u64;

static constexpr int VAMPIRE_NEG_INF = -1000000000;
static constexpr int I32_NEG_INF = -1500000000;
static constexpr int BAND_WARMUP_ROWS = 24;
static constexpr int MAX_UNBANDED_LOCK_ROWS = 160;

struct ScoringParamsGpu {
    int match_score;
    int mismatch_penalty;
    int gap_open_penalty;
    int gap_extend_penalty;
    float homopolymer_alpha;
    float homopolymer_min_scale;
};

struct BStateTaskDesc {
    u64 seq_off;
    u64 trace_off;   // byte offset in trace buffer (fill_trace & traceback)
    u64 b_off;       // i32 element offset in b_trace buffer (fill_trace & traceback)
    u64 seg_out_off; // element offset in SegmentHeaderGpu buffer (traceback only)
    u64 ops_out_off; // byte offset in ops_out buffer (traceback only)
    u32 seq_len;
    u32 motif_off;
    u32 motif_len;
    int seg_open;
    u32 seg_cap;     // max SegmentHeaderGpu entries for this task
    u32 ops_cap;     // max ops bytes for this task
};

struct SegmentHeaderGpu {
    u32 start;
    u32 start_j;
    u32 ops_off; // relative to task's ops_out_off
    u32 ops_len;
};

struct ForwardTaskDesc {
    u64 seq_off;
    u32 seq_len;
    u32 motif_off;
    u32 motif_len;
    u32 band_half_width; // 0 => None (unbanded)
    u32 reverse_seq;     // 0 => forward order, 1 => reverse order
    u32 is_relaxed;      // 0 => strict params, 1 => relaxed params
};

struct ForwardResultGpu {
    int score;
    u32 end_j;
    u32 end_state;
};

struct EditDistCandidate {
    u32 pair_idx;
    u32 a_off;
    u32 la;
    u32 b_off;
    u32 lb;
    u32 shift_r;
};

struct ExtendTaskDesc {
    u64 seq_off;
    u32 seq_len;
    u32 motif_off;
    u32 motif_len;
    u32 band_half_width;
    u32 reverse_seq;
    u32 anchor_end;
    int x_drop;
    u32 max_stagnant;
    u32 global_row_off;
    u32 state_dp_slot;
    u32 resume_flag;
    u32 save_state;
};

struct ExtendStateGpu {
    u32 peak_pos;
    int cur_s;
    int min_s;
    int anchor_score;
    int peak_score;
    int min_after;
    int row_best_j;
    int run_len;
    int prev_si;
    u32 locked;
    u32 stopped;
    int band_peak_s;
    u32 unlocked_rows;
    u32 rows_done;
    u32 _pad0;
    u32 _pad1;
};

struct RefineTaskDesc {
    u64 seq_off;
    u64 trace_off;
    u64 row_start_off;
    u32 seq_len;
    u32 motif_off;
    u32 motif_len;
    u32 band_half_width;
    u32 out_motif_off;
    u32 out_len_idx;
    u32 is_relaxed; // 0 => strict params, 1 => relaxed params
};

struct RefineEndMeta {
    u32 locked_row;
    u32 best_j;
    u32 best_st;
    u32 warmup_rows;
};

struct CheckpointTaskDesc {
    u64 seq_off;
    u64 ckpt_off;
    u64 centers_off;
    u64 ops_out_off;
    u32 seq_len;
    u32 motif_off;
    u32 motif_len;
    u32 band_half_width;
    u32 ops_cap;
    u32 num_blocks;
    u32 _pad0;
    u32 _pad1;
};

struct CheckpointAlignMeta {
    int score;
    u32 best_j;
    u32 best_st;
    u32 locked_row;
    u32 cur_j;
    u32 cur_st;
    u32 ops_written;
    u32 overflow;
};

struct CheckpointBlockJob {
    u64 trace_off;
    u32 task_idx;
    u32 blk_idx;
    u32 row_stride;
    u32 is_banded_blk;
};

struct Phase0SeedJob {
    u64 core_off;
    u32 core_len;
    u32 period;
    u32 seed_bw;
    u32 off;
    u32 _pad0;
    u32 _pad1;
};

struct Phase0SeedOut {
    double ss;
    double rs;
    int strict_raw;
    u32 has_strict;
};

struct Phase0TaskDesc {
    u64 win_off;
    u32 win_len;
    u32 core_rel_start;
    u32 core_len;
    u32 period;
    u32 seed_base;
    u32 n_seeds;
    u32 fold;
    u32 seed_offsets[6];
    u32 _pad;
};

struct Phase0ResultGpu {
    u32 status;        // 0 = Fail, 1 = NeedsRefine, 2 = FastPathExtend
    u32 best_off;
    int s_short_seed;
    u32 seed_cand_len;
};

__device__ __forceinline__ int adaptive_band_width_dev(int m) {
    if (m <= 64) return 0;
    int w = (int)ceil(0.06 * (double)m) + 16;
    if (w < 24) w = 24;
    if (w > 52) w = 52;
    return (2 * w + 1 >= m) ? 0 : w;
}

__device__ __forceinline__ int base_score_dev(s8 si, s8 mj, const ScoringParamsGpu& p) {
    return (si >= 0 && mj >= 0 && si == mj) ? p.match_score : -p.mismatch_penalty;
}

__device__ __forceinline__ void scaled_gap_at_dev(
    int run_len,
    const ScoringParamsGpu& p,
    int& gap_open,
    int& gap_extend
) {
    if (run_len <= 1 || p.homopolymer_alpha <= 0.0f) {
        gap_open = p.gap_open_penalty;
        gap_extend = p.gap_extend_penalty;
        return;
    }
    float raw_scale = 1.0f / (1.0f + p.homopolymer_alpha * (float)(run_len - 1));
    float scale = fmaxf(raw_scale, p.homopolymer_min_scale);
    gap_open = (int)((float)p.gap_open_penalty * scale);
    gap_extend = (int)((float)p.gap_extend_penalty * scale);
}

__device__ __forceinline__ u8 pack_trace_dev(u8 m_src, u8 i_src, u8 d_src) {
    return (u8)((m_src & 3u) | ((i_src & 1u) << 2) | ((d_src & 1u) << 3));
}

// Warp-level parallel cyclic D-state scan matching `anno.rs:730-781` & `dp.rs:177-210`.
// `a[j] = curr_m[prev_j] - gap_open` where `prev_j = (j == 0) ? m - 1 : j - 1`.
// `open_d >= ext_d` preserves d_src=0 on exact ties; wrap strictly requires `wrap_val > curr_d[j]`.
template <bool WRITE_TRACE, bool PREFER_EXTEND_ON_TIE = false>
__device__ __forceinline__ void warp_cyclic_d_relax(
    int lane,
    int m,
    int gap_open,
    int gap_extend,
    const int* curr_m,
    int* curr_d,
    u8* trace_row
) {
    if (m == 1) {
        if (lane == 0) {
            curr_d[0] = curr_m[0] - gap_open;
            // trace bit 3 already 0
        }
        __syncwarp(0xffffffffu);
        return;
    }

    if (gap_extend > 0 && gap_open >= gap_extend) {
        int running_max = I32_NEG_INF;
        int n_tiles = (m + 31) >> 5;
        for (int tile = 0; tile < n_tiles; ++tile) {
            int tile_base = tile << 5;
            int j = tile_base + lane;
            bool valid = (j < m);
            int c_j = I32_NEG_INF;
            if (valid) {
                int prev_j = (j == 0) ? (m - 1) : (j - 1);
                int a_j = curr_m[prev_j] - gap_open;
                c_j = a_j + j * gap_extend;
            }

            int p = c_j;
            for (int delta = 1; delta < 32; delta <<= 1) {
                int up = __shfl_up_sync(0xffffffffu, p, delta);
                if (lane >= delta && up > p) {
                    p = up;
                }
            }

            int global_p = (running_max > p) ? running_max : p;
            int left_p = __shfl_up_sync(0xffffffffu, global_p, 1);
            int prev_p = (lane == 0) ? running_max : left_p;

            if (valid) {
                int d_pre = global_p - j * gap_extend;
                curr_d[j] = d_pre;
                if (WRITE_TRACE && j > 0) {
                    bool use_ext = PREFER_EXTEND_ON_TIE ? (c_j <= prev_p) : (c_j < prev_p);
                    if (use_ext) trace_row[j] |= (u8)(1u << 3);
                }
            }

            int remain = m - tile_base;
            int last_lane = (remain >= 32) ? 31 : (remain - 1);
            running_max = __shfl_sync(0xffffffffu, global_p, last_lane);
        }

        // Now `running_max` holds p_{m-1} across all 32 lanes.
        // Note: initial wrap_val at j=0 equals p_{m-1} - m * gap_extend.
        int wrap_base = running_max - m * gap_extend;
        for (int j = lane; j < m; j += 32) {
            int w_j = wrap_base - j * gap_extend;
            if (w_j > curr_d[j]) {
                curr_d[j] = w_j;
                if (WRITE_TRACE) {
                    trace_row[j] |= (u8)(1u << 3);
                }
            }
        }
        __syncwarp(0xffffffffu);
    } else {
        // Rare edge-case fallback (non-positive gap_extend or gap_open < gap_extend)
            if (lane == 0) {
            curr_d[0] = curr_m[m - 1] - gap_open;
            for (int j = 1; j < m; ++j) {
                int open_d = curr_m[j - 1] - gap_open;
                int ext_d = curr_d[j - 1] - gap_extend;
                bool use_open = PREFER_EXTEND_ON_TIE ? (open_d > ext_d) : (open_d >= ext_d);
                if (use_open) {
                    curr_d[j] = open_d;
                } else {
                    curr_d[j] = ext_d;
                    if (WRITE_TRACE) trace_row[j] |= (u8)(1u << 3);
                }
            }
            for (int pass = 0; pass < m; ++pass) {
                bool changed = false;
                for (int j = 0; j < m; ++j) {
                    int prev_j = (j == 0) ? (m - 1) : (j - 1);
                    int open_d = curr_m[prev_j] - gap_open;
                    int ext_d = curr_d[prev_j] - gap_extend;
                    bool use_open = PREFER_EXTEND_ON_TIE ? (open_d > ext_d) : (open_d >= ext_d);
                    int cand = use_open ? open_d : ext_d;
                    u8 st = use_open ? 0u : 1u;
                    if (cand > curr_d[j]) {
                        curr_d[j] = cand;
                        if (WRITE_TRACE) {
                            if (st == 1u) trace_row[j] |= (u8)(1u << 3);
                            else trace_row[j] &= (u8)~(1u << 3);
                        }
                        changed = true;
                    }
                }
                if (!changed) break;
            }
        }
        __syncwarp(0xffffffffu);
    }
}

template <bool WRITE_TRACE>
__device__ __forceinline__ void bstate_cyclic_dp_warp(
    int lane,
    int* s_buf,
    u32 stride_ints,
    const s8* seq,
    u32 n,
    const s8* motif,
    u32 m_u32,
    int seg_open,
    const ScoringParamsGpu& p,
    u8* trace_base,
    int* b_trace_base,
    int& out_final_b,
    u32& out_n_exits
) {
    int m = (int)m_u32;
    int* prev_m = s_buf;
    int* prev_i = prev_m + m;
    int* prev_d = prev_i + m;
    int* curr_m = prev_d + m;
    int* curr_i = curr_m + m;
    int* curr_d = curr_i + m;
    s8* s_motif = (s8*)(curr_d + m);
    u8* s_tr = (u8*)(s_motif + m);

    for (int j = lane; j < m; j += 32) {
        prev_m[j] = VAMPIRE_NEG_INF;
        prev_i[j] = VAMPIRE_NEG_INF;
        prev_d[j] = VAMPIRE_NEG_INF;
        s_motif[j] = motif[j];
    }
    __syncwarp(0xffffffffu);

    int prev_b = 0;
    u32 n_exits = 0u;
    int run_len = 0;
    s8 prev_si = -128;

    for (u32 i = 0; i < n; ++i) {
        s8 si = seq[i];
        if (i > 0u && si == prev_si && si >= 0) {
            run_len += 1;
        } else {
            run_len = 1;
        }
        prev_si = si;

        int gap_open, gap_extend;
        scaled_gap_at_dev(run_len, p, gap_open, gap_extend);

        u8* trace_row = WRITE_TRACE ? (trace_base + (u64)i * (u64)m_u32) : nullptr;

        int best_m_val = VAMPIRE_NEG_INF;
        int best_m_j = 0;
        int from_b = prev_b - seg_open;

        for (int j = lane; j < m; j += 32) {
            int prev_j = (j == 0) ? (m - 1) : (j - 1);
            int s = base_score_dev(si, s_motif[j], p);

            int best_p = prev_m[prev_j];
            u8 m_src = 0u;
            int pi = prev_i[prev_j];
            if (pi > best_p) {
                best_p = pi;
                m_src = 1u;
            }
            int pd = prev_d[prev_j];
            if (pd > best_p) {
                best_p = pd;
                m_src = 2u;
            }
            int cm;
            if (from_b >= best_p) {
                m_src = 3u;
                cm = from_b + s;
            } else {
                cm = best_p + s;
            }
            curr_m[j] = cm;
            if (cm > best_m_val || (cm == best_m_val && j < best_m_j)) {
                best_m_val = cm;
                best_m_j = j;
            }

            int open_i = prev_m[j] - gap_open;
            int ext_i = prev_i[j] - gap_extend;
            int ci = (open_i >= ext_i) ? open_i : ext_i;
            u8 i_src = (open_i >= ext_i) ? 0u : 1u;
            curr_i[j] = ci;

            if (WRITE_TRACE) {
                s_tr[j] = pack_trace_dev(m_src, i_src, 0u);
            }
        }
        __syncwarp(0xffffffffu);

        // Warp argmax across `best_m_val` breaking ties by smallest `j` (matches sequential 0..m `if cm > best_m_val`)
        for (int offset = 16; offset > 0; offset >>= 1) {
            int o_val = __shfl_down_sync(0xffffffffu, best_m_val, offset);
            int o_j = __shfl_down_sync(0xffffffffu, best_m_j, offset);
            if (o_val > best_m_val || (o_val == best_m_val && o_j < best_m_j)) {
                best_m_val = o_val;
                best_m_j = o_j;
            }
        }
        best_m_val = __shfl_sync(0xffffffffu, best_m_val, 0);
        best_m_j = __shfl_sync(0xffffffffu, best_m_j, 0);

        warp_cyclic_d_relax<WRITE_TRACE>(lane, m, gap_open, gap_extend, curr_m, curr_d, s_tr);
        if (WRITE_TRACE) {
            for (int j = lane; j < m; j += 32) {
                trace_row[j] = s_tr[j];
            }
        }

        if (best_m_val > prev_b) {
            prev_b = best_m_val;
            n_exits += 1u;
            if (WRITE_TRACE && lane == 0) {
                b_trace_base[i] = best_m_j;
            }
        } else {
            if (WRITE_TRACE && lane == 0) {
                b_trace_base[i] = -1;
            }
        }

        int* tmp_m = prev_m; prev_m = curr_m; curr_m = tmp_m;
        int* tmp_i = prev_i; prev_i = curr_i; curr_i = tmp_i;
        int* tmp_d = prev_d; prev_d = curr_d; curr_d = tmp_d;
        __syncwarp(0xffffffffu);
    }

    out_final_b = prev_b;
    out_n_exits = n_exits;
}

extern "C" __global__ void bstate_cyclic_dp_score_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const BStateTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu params,
    int* __restrict__ out_final_b,
    u32* __restrict__ out_n_exits
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    BStateTaskDesc desc = tasks[t];
    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;

    int final_b = 0;
    u32 n_exits = 0u;
    bstate_cyclic_dp_warp<false>(
        lane,
        s_warp,
        smem_stride_ints,
        seqs + desc.seq_off,
        desc.seq_len,
        motifs + desc.motif_off,
        desc.motif_len,
        desc.seg_open,
        params,
        nullptr,
        nullptr,
        final_b,
        n_exits
    );
    if (lane == 0) {
        out_final_b[t] = final_b;
        out_n_exits[t] = n_exits;
    }
}

extern "C" __global__ void bstate_dp_fill_trace_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const BStateTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu params,
    u8* __restrict__ trace_buf,
    int* __restrict__ b_trace_buf
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    BStateTaskDesc desc = tasks[t];
    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;

    int final_b = 0;
    u32 n_exits = 0u;
    bstate_cyclic_dp_warp<true>(
        lane,
        s_warp,
        smem_stride_ints,
        seqs + desc.seq_off,
        desc.seq_len,
        motifs + desc.motif_off,
        desc.motif_len,
        desc.seg_open,
        params,
        trace_buf + desc.trace_off,
        b_trace_buf + desc.b_off,
        final_b,
        n_exits
    );
}

__device__ __forceinline__ void set_op_2bit(u8* buf, u32 idx, u8 code) {
    u32 byte_idx = idx >> 2;
    u32 shift = (idx & 3u) << 1;
    if ((idx & 3u) == 0u) {
        buf[byte_idx] = (u8)(code & 3u);
    } else {
        buf[byte_idx] = (u8)((buf[byte_idx] & ~(3u << shift)) | ((code & 3u) << shift));
    }
}

__device__ __forceinline__ void swap_op_2bit(u8* buf, u32 lo, u32 hi) {
    u32 b_lo = lo >> 2;
    u32 s_lo = (lo & 3u) << 1;
    u32 b_hi = hi >> 2;
    u32 s_hi = (hi & 3u) << 1;
    u8 v_lo = (buf[b_lo] >> s_lo) & 3u;
    u8 v_hi = (buf[b_hi] >> s_hi) & 3u;
    if (b_lo == b_hi) {
        u8 cur = buf[b_lo];
        cur = (u8)((cur & ~(3u << s_lo) & ~(3u << s_hi)) | (v_hi << s_lo) | (v_lo << s_hi));
        buf[b_lo] = cur;
    } else {
        buf[b_lo] = (u8)((buf[b_lo] & ~(3u << s_lo)) | (v_hi << s_lo));
        buf[b_hi] = (u8)((buf[b_hi] & ~(3u << s_hi)) | (v_lo << s_hi));
    }
}

// On-device traceback: runs right after `bstate_dp_fill_trace_kernel` in VRAM so the huge `trace[n*m]`
// buffer is NEVER copied across PCIe. Operations are 2-bit packed (`0:'='`, `1:'X'`, `2:'I'`, `3:'D'`)
// to cut D2H PCIe bandwidth by 4x!
extern "C" __global__ void bstate_dp_traceback_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const BStateTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    const u8* __restrict__ trace_buf,
    const int* __restrict__ b_trace_buf,
    SegmentHeaderGpu* __restrict__ seg_out,
    u32* __restrict__ out_n_segs,
    u8* __restrict__ ops_out,
    u32* __restrict__ out_ops_used,
    u8* __restrict__ overflow_flags
) {
    u32 t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= num_tasks) return;

    BStateTaskDesc desc = tasks[t];
    u32 n = desc.seq_len;
    u32 m = desc.motif_len;
    if (n == 0u || m == 0u) {
        out_n_segs[t] = 0u;
        out_ops_used[t] = 0u;
        overflow_flags[t] = 0u;
        return;
    }

    const s8* seq = seqs + desc.seq_off;
    const s8* motif = motifs + desc.motif_off;
    const u8* trace = trace_buf + desc.trace_off;
    const int* b_trace = b_trace_buf + desc.b_off;
    SegmentHeaderGpu* my_segs = seg_out + desc.seg_out_off;
    u8* my_ops = ops_out + desc.ops_out_off;

    u32 seg_count = 0u;
    u32 ops_used = 0u;
    u8 overflow = 0u;

    i64 cur_i = (i64)n - 1LL;
    while (cur_i >= 0LL) {
        int j_exit = b_trace[cur_i];
        if (j_exit < 0) {
            cur_i -= 1LL;
            continue;
        }
        if (seg_count >= desc.seg_cap) {
            overflow = 1u;
            break;
        }

        u32 r = (u32)cur_i;
        u32 c = (u32)j_exit;
        u8 st = 0u;
        u32 ops_start = ops_used;
        u32 seg_start = 0u;
        u32 start_j = 0u;

        while (true) {
            u8 tr = trace[(u64)r * (u64)m + (u64)c];
            if (st == 0u) {
                if (ops_used >= desc.ops_cap) {
                    overflow = 1u;
                    break;
                }
                s8 sr = seq[r];
                s8 mc = motif[c];
                set_op_2bit(my_ops, ops_used++, (sr >= 0 && mc >= 0 && sr == mc) ? 0u : 1u);
                u8 m_src = tr & 3u;
                if (m_src == 3u || r == 0u) {
                    seg_start = r;
                    start_j = c;
                    break;
                }
                r -= 1u;
                c = (c == 0u) ? (m - 1u) : (c - 1u);
                st = m_src;
            } else if (st == 1u) {
                if (ops_used >= desc.ops_cap) {
                    overflow = 1u;
                    break;
                }
                set_op_2bit(my_ops, ops_used++, 2u);
                u8 i_src = (tr >> 2) & 1u;
                if (r == 0u) {
                    seg_start = 0u;
                    start_j = (c + 1u) % m;
                    break;
                }
                r -= 1u;
                st = (i_src == 0u) ? 0u : 1u;
            } else {
                if (ops_used >= desc.ops_cap) {
                    overflow = 1u;
                    break;
                }
                set_op_2bit(my_ops, ops_used++, 3u);
                u8 d_src = (tr >> 3) & 1u;
                c = (c == 0u) ? (m - 1u) : (c - 1u);
                st = (d_src == 0u) ? 0u : 2u;
            }
        }

        if (overflow) {
            break;
        }

        // Reverse my_ops[ops_start .. ops_used] in-place (2-bit packed) so ops are in forward order
        u32 ops_len = ops_used - ops_start;
        u32 lo = ops_start;
        u32 hi = ops_used - 1u;
        while (lo < hi) {
            swap_op_2bit(my_ops, lo, hi);
            lo += 1u;
            hi -= 1u;
        }

        SegmentHeaderGpu hdr;
        hdr.start = seg_start;
        hdr.start_j = start_j;
        hdr.ops_off = ops_start;
        hdr.ops_len = ops_len;
        my_segs[seg_count++] = hdr;

        cur_i = (i64)seg_start - 1LL;
    }

    out_n_segs[t] = seg_count;
    out_ops_used[t] = ops_used;
    overflow_flags[t] = overflow;
}

// Shared warp banded D-scan helper for forward scoring, refine, and checkpoint replay.
template <bool WRITE_TRACE, bool TRACE_COMPACT, bool PREFER_EXTEND_ON_TIE, bool TRACK_BEST>
__device__ __forceinline__ void warp_banded_d_scan_impl(
    int lane,
    int m,
    int start_j,
    int width,
    int gap_open,
    int gap_extend,
    const int* curr_m,
    int* curr_d,
    u8* trace_row,
    int& out_d_best_s,
    int& out_d_best_key
) {
    int db_s = VAMPIRE_NEG_INF;
    int db_k = 0x7fffffff;
    if (gap_extend > 0) {
        int running_max = I32_NEG_INF;
        int n_tiles = (width + 31) >> 5;
        for (int tile = 0; tile < n_tiles; ++tile) {
            int tile_base = tile << 5;
            int step = tile_base + lane;
            bool valid = (step < width);
            int c_s = I32_NEG_INF;
            int j_cur = 0;
            if (valid) {
                j_cur = start_j + step;
                if (j_cur >= m) j_cur -= m;
                if (step == 0) {
                    c_s = VAMPIRE_NEG_INF;
                } else {
                    int prev_j = (j_cur == 0) ? (m - 1) : (j_cur - 1);
                    int a_s = curr_m[prev_j] - gap_open;
                    c_s = a_s + step * gap_extend;
                }
            }
            int pv = c_s;
            for (int delta = 1; delta < 32; delta <<= 1) {
                int up = __shfl_up_sync(0xffffffffu, pv, delta);
                if (lane >= delta && up > pv) pv = up;
            }
            int gp = (running_max > pv) ? running_max : pv;
            int left_p = __shfl_up_sync(0xffffffffu, gp, 1);
            int prev_p = (lane == 0) ? running_max : left_p;
            if (valid && step > 0) {
                int cd = gp - step * gap_extend;
                curr_d[j_cur] = cd;
                if (TRACK_BEST) {
                    int kd = (step << 2) | 2;
                    if (cd > db_s || (cd == db_s && kd < db_k)) {
                        db_s = cd; db_k = kd;
                    }
                }
                if (WRITE_TRACE) {
                    bool use_ext = PREFER_EXTEND_ON_TIE ? (c_s <= prev_p) : (c_s < prev_p);
                    if (use_ext) {
                        int t_idx = TRACE_COMPACT ? step : j_cur;
                        trace_row[t_idx] |= (u8)(1u << 3);
                    }
                }
            }
            int remain = width - tile_base;
            int last_lane = (remain >= 32) ? 31 : (remain - 1);
            running_max = __shfl_sync(0xffffffffu, gp, last_lane);
        }
    } else if (lane == 0) {
        for (int step = 1; step < width; ++step) {
            int j = start_j + step;
            if (j >= m) j -= m;
            int prev_j = (j == 0) ? (m - 1) : (j - 1);
            int open_d = curr_m[prev_j] - gap_open;
            int ext_d = curr_d[prev_j] - gap_extend;
            bool use_open = PREFER_EXTEND_ON_TIE ? (open_d > ext_d) : (open_d >= ext_d);
            int cd = use_open ? open_d : ext_d;
            curr_d[j] = cd;
            if (TRACK_BEST) {
                int kd = (step << 2) | 2;
                if (cd > db_s || (cd == db_s && kd < db_k)) {
                    db_s = cd; db_k = kd;
                }
            }
            if (WRITE_TRACE && !use_open) {
                int t_idx = TRACE_COMPACT ? step : j;
                trace_row[t_idx] |= (u8)(1u << 3);
            }
        }
    }
    if (TRACK_BEST) {
        out_d_best_s = db_s;
        out_d_best_key = db_k;
    }
    __syncwarp(0xffffffffu);
}

template <bool WRITE_TRACE, bool TRACE_COMPACT, bool PREFER_EXTEND_ON_TIE>
__device__ __forceinline__ void warp_banded_d_scan(
    int lane,
    int m,
    int start_j,
    int width,
    int gap_open,
    int gap_extend,
    const int* curr_m,
    int* curr_d,
    u8* trace_row
) {
    int ds = 0, dk = 0;
    warp_banded_d_scan_impl<WRITE_TRACE, TRACE_COMPACT, PREFER_EXTEND_ON_TIE, false>(
        lane, m, start_j, width, gap_open, gap_extend, curr_m, curr_d, trace_row, ds, dk
    );
}

// Shared warp single-row cyclic/banded step (matching `dp.rs:step_dp_row`).
// `prev2_start_j < 0` clears full `0..m`; `>= 0` clears only the stale `width` slots from 2 rows prior.
__device__ __forceinline__ void warp_step_dp_row_notrace(
    int lane,
    s8 si,
    int m,
    int gap_open,
    int gap_extend,
    const ScoringParamsGpu& p,
    const s8* s_motif,
    const int* prev_m,
    const int* prev_i,
    const int* prev_d,
    int* curr_m,
    int* curr_i,
    int* curr_d,
    bool use_full,
    int center_j,
    int bw,
    int prev2_start_j,
    int& out_best_s,
    int& out_best_j,
    int& out_best_st,
    int& out_start_j
) {
    int row_best_s = VAMPIRE_NEG_INF;
    int row_best_key = 0x7fffffff;

    if (use_full) {
        out_start_j = -1;
        for (int j = lane; j < m; j += 32) {
            int prev_j = (j == 0) ? (m - 1) : (j - 1);
            int s = base_score_dev(si, s_motif[j], p);
            int bp = prev_m[prev_j];
            int pi = prev_i[prev_j];
            int pd = prev_d[prev_j];
            if (pi > bp) bp = pi;
            if (pd > bp) bp = pd;
            int vm = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);
            curr_m[j] = vm;
            int km = (0 << 16) | j;
            if (vm > row_best_s || (vm == row_best_s && km < row_best_key)) {
                row_best_s = vm; row_best_key = km;
            }

            int open_i = prev_m[j] - gap_open;
            int ext_i = prev_i[j] - gap_extend;
            int vi = (open_i >= ext_i) ? open_i : ext_i;
            curr_i[j] = vi;
            int ki = (1 << 16) | j;
            if (vi > row_best_s || (vi == row_best_s && ki < row_best_key)) {
                row_best_s = vi; row_best_key = ki;
            }
        }
        __syncwarp(0xffffffffu);
        warp_cyclic_d_relax<false, false>(lane, m, gap_open, gap_extend, curr_m, curr_d, nullptr);

        for (int j = lane; j < m; j += 32) {
            int cd = curr_d[j];
            int kd = (2 << 16) | j;
            if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                row_best_s = cd; row_best_key = kd;
            }
        }
    } else {
        int start_j = (center_j >= bw) ? (center_j - bw) : (center_j + m - bw);
        int width = 2 * bw + 1;
        out_start_j = start_j;
        if (prev2_start_j < 0) {
            for (int j = lane; j < m; j += 32) {
                curr_m[j] = VAMPIRE_NEG_INF;
                curr_i[j] = VAMPIRE_NEG_INF;
                curr_d[j] = VAMPIRE_NEG_INF;
            }
        } else {
            for (int step = lane; step < width; step += 32) {
                int j = prev2_start_j + step;
                if (j >= m) j -= m;
                curr_m[j] = VAMPIRE_NEG_INF;
                curr_i[j] = VAMPIRE_NEG_INF;
                curr_d[j] = VAMPIRE_NEG_INF;
            }
        }
        __syncwarp(0xffffffffu);
        for (int step = lane; step < width; step += 32) {
            int j = start_j + step;
            if (j >= m) j -= m;
            int prev_j = (j == 0) ? (m - 1) : (j - 1);
            int s = base_score_dev(si, s_motif[j], p);
            int bp = prev_m[prev_j];
            int pi = prev_i[prev_j];
            int pd = prev_d[prev_j];
            if (pi > bp) bp = pi;
            if (pd > bp) bp = pd;
            int vm = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);
            curr_m[j] = vm;
            int km = (step << 2) | 0;
            if (vm > row_best_s || (vm == row_best_s && km < row_best_key)) {
                row_best_s = vm; row_best_key = km;
            }

            int open_i = prev_m[j] - gap_open;
            int ext_i = prev_i[j] - gap_extend;
            int vi = (open_i >= ext_i) ? open_i : ext_i;
            curr_i[j] = vi;
            int ki = (step << 2) | 1;
            if (vi > row_best_s || (vi == row_best_s && ki < row_best_key)) {
                row_best_s = vi; row_best_key = ki;
            }
        }
        __syncwarp(0xffffffffu);
        int d_best_s = VAMPIRE_NEG_INF;
        int d_best_key = 0x7fffffff;
        warp_banded_d_scan_impl<false, false, false, true>(
            lane, m, start_j, width, gap_open, gap_extend, curr_m, curr_d, nullptr,
            d_best_s, d_best_key
        );
        if (d_best_s > row_best_s || (d_best_s == row_best_s && d_best_key < row_best_key)) {
            row_best_s = d_best_s; row_best_key = d_best_key;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        int o_s = __shfl_down_sync(0xffffffffu, row_best_s, offset);
        int o_k = __shfl_down_sync(0xffffffffu, row_best_key, offset);
        if (o_s > row_best_s || (o_s == row_best_s && o_k < row_best_key)) {
            row_best_s = o_s;
            row_best_key = o_k;
        }
    }
    row_best_s = __shfl_sync(0xffffffffu, row_best_s, 0);
    row_best_key = __shfl_sync(0xffffffffu, row_best_key, 0);

    out_best_s = row_best_s;
    if (use_full) {
        if (row_best_s <= VAMPIRE_NEG_INF) {
            out_best_st = 0;
            out_best_j = 0;
        } else {
            out_best_st = (row_best_key >> 16) & 3;
            out_best_j = row_best_key & 0xffff;
        }
    } else if (row_best_s <= VAMPIRE_NEG_INF) {
        int start_j = (center_j >= bw) ? (center_j - bw) : (center_j + m - bw);
        out_best_st = 0;
        out_best_j = start_j;
    } else {
        int start_j = (center_j >= bw) ? (center_j - bw) : (center_j + m - bw);
        int step = row_best_key >> 2;
        out_best_st = row_best_key & 3;
        int oj = start_j + step;
        if (oj >= m) oj -= m;
        out_best_j = oj;
    }
}

// Register-fused compact-band cyclic DP step (1 __syncwarp per row, no D-scan reload).
// When `prev_is_compact` is true, `prev_{m,i,d}` hold `width` contiguous slots starting at
// logical column `prev_start_j`; otherwise they hold full `[0..m)` rows (smem or global `my_dp`).
// Outputs `bc_{m,i,d}[0..width)` indexed from logical column `start_j`.
__device__ __forceinline__ void warp_step_compact_band_notrace(
    int lane,
    s8 si,
    int m,
    int width,
    int start_j,
    int prev_start_j,
    bool prev_is_compact,
    int gap_open,
    int gap_extend,
    const ScoringParamsGpu& p,
    const s8* s_motif,
    const int* prev_m,
    const int* prev_i,
    const int* prev_d,
    int* bc_m,
    int* bc_i,
    int* bc_d,
    int& out_best_s,
    int& out_best_j,
    int& out_best_st
) {
    int delta = start_j - prev_start_j;
    if (delta < 0) delta += m;

    int row_best_s = VAMPIRE_NEG_INF;
    int row_best_key = 0x7fffffff;
    int running_max = I32_NEG_INF;
    int prev_tile_last_vm = VAMPIRE_NEG_INF;
    int n_tiles = (width + 31) >> 5;

    for (int tile = 0; tile < n_tiles; ++tile) {
        int tile_base = tile << 5;
        int step = tile_base + lane;
        bool valid = (step < width);

        int vm = VAMPIRE_NEG_INF;
        int vi = VAMPIRE_NEG_INF;
        if (valid) {
            int j = start_j + step;
            if (j >= m) j -= m;

            int pm_u, pi_u;
            int pm_d, pi_d, pd_d;
            if (prev_is_compact) {
                int u = step + delta;
                if (u >= m) u -= m;
                if (u < width) {
                    pm_u = prev_m[u];
                    pi_u = prev_i[u];
                } else {
                    pm_u = VAMPIRE_NEG_INF;
                    pi_u = VAMPIRE_NEG_INF;
                }
                int d_idx = (u == 0) ? (m - 1) : (u - 1);
                if (d_idx < width) {
                    pm_d = prev_m[d_idx];
                    pi_d = prev_i[d_idx];
                    pd_d = prev_d[d_idx];
                } else {
                    pm_d = VAMPIRE_NEG_INF;
                    pi_d = VAMPIRE_NEG_INF;
                    pd_d = VAMPIRE_NEG_INF;
                }
            } else {
                int prev_j = (j == 0) ? (m - 1) : (j - 1);
                pm_u = prev_m[j];
                pi_u = prev_i[j];
                pm_d = prev_m[prev_j];
                pi_d = prev_i[prev_j];
                pd_d = prev_d[prev_j];
            }

            int s = base_score_dev(si, s_motif[j], p);
            int bp = pm_d;
            if (pi_d > bp) bp = pi_d;
            if (pd_d > bp) bp = pd_d;
            vm = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);
            bc_m[step] = vm;
            int km = (step << 2) | 0;
            if (vm > row_best_s || (vm == row_best_s && km < row_best_key)) {
                row_best_s = vm; row_best_key = km;
            }

            int open_i = pm_u - gap_open;
            int ext_i = pi_u - gap_extend;
            vi = (open_i >= ext_i) ? open_i : ext_i;
            bc_i[step] = vi;
            int ki = (step << 2) | 1;
            if (vi > row_best_s || (vi == row_best_s && ki < row_best_key)) {
                row_best_s = vi; row_best_key = ki;
            }
        }

        if (gap_extend > 0) {
            int vm_left = __shfl_up_sync(0xffffffffu, vm, 1);
            int prev_vm = (lane == 0) ? prev_tile_last_vm : vm_left;
            prev_tile_last_vm = __shfl_sync(0xffffffffu, vm, 31);

            int c_s = (!valid)
                ? I32_NEG_INF
                : ((step == 0) ? VAMPIRE_NEG_INF : ((prev_vm - gap_open) + step * gap_extend));
            int pv = c_s;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xffffffffu, pv, off);
                if (lane >= off && up > pv) pv = up;
            }
            int gp = (running_max > pv) ? running_max : pv;
            if (valid) {
                int cd = (step == 0) ? VAMPIRE_NEG_INF : (gp - step * gap_extend);
                bc_d[step] = cd;
                if (step > 0) {
                    int kd = (step << 2) | 2;
                    if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                        row_best_s = cd; row_best_key = kd;
                    }
                }
            }
            int remain = width - tile_base;
            int last_lane = (remain >= 32) ? 31 : (remain - 1);
            running_max = __shfl_sync(0xffffffffu, gp, last_lane);
        }
    }

    if (gap_extend == 0) {
        __syncwarp(0xffffffffu);
        if (lane == 0) {
            bc_d[0] = VAMPIRE_NEG_INF;
            int prev_d_val = VAMPIRE_NEG_INF;
            for (int step = 1; step < width; ++step) {
                int open_d = bc_m[step - 1] - gap_open;
                int ext_d = prev_d_val - gap_extend;
                int cd = (open_d >= ext_d) ? open_d : ext_d;
                bc_d[step] = cd;
                prev_d_val = cd;
                int kd = (step << 2) | 2;
                if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                    row_best_s = cd; row_best_key = kd;
                }
            }
        }
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        int o_s = __shfl_down_sync(0xffffffffu, row_best_s, offset);
        int o_k = __shfl_down_sync(0xffffffffu, row_best_key, offset);
        if (o_s > row_best_s || (o_s == row_best_s && o_k < row_best_key)) {
            row_best_s = o_s;
            row_best_key = o_k;
        }
    }
    row_best_s = __shfl_sync(0xffffffffu, row_best_s, 0);
    row_best_key = __shfl_sync(0xffffffffu, row_best_key, 0);

    out_best_s = row_best_s;
    if (row_best_s <= VAMPIRE_NEG_INF) {
        out_best_st = 0;
        out_best_j = start_j;
    } else {
        int step = row_best_key >> 2;
        out_best_st = row_best_key & 3;
        int oj = start_j + step;
        if (oj >= m) oj -= m;
        out_best_j = oj;
    }
}

__device__ __forceinline__ void load_compact_regs_from_smem(
    int lane,
    int width,
    const int* sm_m,
    const int* sm_i,
    const int* sm_d,
    int (&rm)[4],
    int (&ri)[4],
    int (&rd)[4]
) {
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        int step = (tile << 5) + lane;
        if (step < width) {
            rm[tile] = sm_m[step];
            ri[tile] = sm_i[step];
            rd[tile] = sm_d[step];
        } else {
            rm[tile] = VAMPIRE_NEG_INF;
            ri[tile] = VAMPIRE_NEG_INF;
            rd[tile] = VAMPIRE_NEG_INF;
        }
    }
}

__device__ __forceinline__ void save_compact_regs_to_row(
    int lane,
    int m,
    int width,
    int start_j,
    const int (&rm)[4],
    const int (&ri)[4],
    const int (&rd)[4],
    int* dst_base
) {
    for (int j = lane; j < 3 * m; j += 32) {
        dst_base[j] = VAMPIRE_NEG_INF;
    }
    __syncwarp(0xffffffffu);
    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        int step = (tile << 5) + lane;
        if (step < width) {
            int j = start_j + step;
            if (j >= m) j -= m;
            dst_base[j] = rm[tile];
            dst_base[m + j] = ri[tile];
            dst_base[2 * m + j] = rd[tile];
        }
    }
}

// Register-resident compact-band cyclic DP step (0 smem reads/writes for DP state & 0 __syncwarp
// on the common delta==1 and delta==0 band-tracking paths). Matches `warp_step_compact_band_notrace`
// bit-for-bit; assumes `width = 2 * bw + 1 <= 105` (`n_tiles <= 4`) and `width < m`.
__device__ __forceinline__ void warp_step_compact_band_reg_notrace(
    int lane,
    s8 si,
    int m,
    int width,
    int start_j,
    int prev_start_j,
    int gap_open,
    int gap_extend,
    const ScoringParamsGpu& p,
    const s8* s_motif,
    int (&rm)[4],
    int (&ri)[4],
    int (&rd)[4],
    int* tmp_bp_m,
    int* tmp_bp_i,
    int* tmp_bp_d,
    int* tmp_bc_m,
    int* tmp_bc_i,
    int* tmp_bc_d,
    int& out_best_s,
    int& out_best_j,
    int& out_best_st
) {
    int delta = start_j - prev_start_j;
    if (delta < 0) delta += m;

    if (gap_extend > 0 && (delta == 1 || delta == 0)) {
        int n_tiles = (width + 31) >> 5;
        int row_best_s = VAMPIRE_NEG_INF;
        int row_best_key = 0x7fffffff;
        int running_max = I32_NEG_INF;
        int prev_tile_last_vm = VAMPIRE_NEG_INF;

        if (delta == 1) {
            int next_m0 = __shfl_sync(0xffffffffu, rm[1], 0);
            int next_m1 = __shfl_sync(0xffffffffu, rm[2], 0);
            int next_m2 = __shfl_sync(0xffffffffu, rm[3], 0);
            int next_i0 = __shfl_sync(0xffffffffu, ri[1], 0);
            int next_i1 = __shfl_sync(0xffffffffu, ri[2], 0);
            int next_i2 = __shfl_sync(0xffffffffu, ri[3], 0);

            #pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
                int sh_m = __shfl_down_sync(0xffffffffu, rm[tile], 1);
                int sh_i = __shfl_down_sync(0xffffffffu, ri[tile], 1);
                if (tile < n_tiles) {
                    int tile_base = tile << 5;
                    int step = tile_base + lane;
                    bool valid = (step < width);

                    int vm = VAMPIRE_NEG_INF;
                    int vi = VAMPIRE_NEG_INF;
                    if (valid) {
                        int j = start_j + step;
                        if (j >= m) j -= m;

                        int pm_d = rm[tile];
                        int pi_d = ri[tile];
                        int pd_d = rd[tile];
                        int head_m = (tile == 0) ? next_m0 : ((tile == 1) ? next_m1 : ((tile == 2) ? next_m2 : VAMPIRE_NEG_INF));
                        int head_i = (tile == 0) ? next_i0 : ((tile == 1) ? next_i1 : ((tile == 2) ? next_i2 : VAMPIRE_NEG_INF));
                        int pm_u = VAMPIRE_NEG_INF;
                        int pi_u = VAMPIRE_NEG_INF;
                        if (step + 1 < width) {
                            pm_u = (lane == 31) ? head_m : sh_m;
                            pi_u = (lane == 31) ? head_i : sh_i;
                        }

                        int s = base_score_dev(si, s_motif[j], p);
                        int bp = pm_d;
                        if (pi_d > bp) bp = pi_d;
                        if (pd_d > bp) bp = pd_d;
                        vm = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);
                        int km = (step << 2) | 0;
                        if (vm > row_best_s || (vm == row_best_s && km < row_best_key)) {
                            row_best_s = vm; row_best_key = km;
                        }

                        int open_i = pm_u - gap_open;
                        int ext_i = pi_u - gap_extend;
                        vi = (open_i >= ext_i) ? open_i : ext_i;
                        int ki = (step << 2) | 1;
                        if (vi > row_best_s || (vi == row_best_s && ki < row_best_key)) {
                            row_best_s = vi; row_best_key = ki;
                        }
                    }

                    int vm_left = __shfl_up_sync(0xffffffffu, vm, 1);
                    int prev_vm = (lane == 0) ? prev_tile_last_vm : vm_left;
                    prev_tile_last_vm = __shfl_sync(0xffffffffu, vm, 31);

                    int c_s = (!valid)
                        ? I32_NEG_INF
                        : ((step == 0) ? VAMPIRE_NEG_INF : ((prev_vm - gap_open) + step * gap_extend));
                    int pv = c_s;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        int up = __shfl_up_sync(0xffffffffu, pv, off);
                        if (lane >= off && up > pv) pv = up;
                    }
                    int gp = (running_max > pv) ? running_max : pv;
                    int cd = VAMPIRE_NEG_INF;
                    if (valid) {
                        cd = (step == 0) ? VAMPIRE_NEG_INF : (gp - step * gap_extend);
                        if (step > 0) {
                            int kd = (step << 2) | 2;
                            if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                                row_best_s = cd; row_best_key = kd;
                            }
                        }
                    }
                    int remain = width - tile_base;
                    int last_lane = (remain >= 32) ? 31 : (remain - 1);
                    running_max = __shfl_sync(0xffffffffu, gp, last_lane);

                    rm[tile] = vm;
                    ri[tile] = vi;
                    rd[tile] = cd;
                }
            }
        } else {
            int prev_m1 = __shfl_sync(0xffffffffu, rm[0], 31);
            int prev_m2 = __shfl_sync(0xffffffffu, rm[1], 31);
            int prev_m3 = __shfl_sync(0xffffffffu, rm[2], 31);
            int prev_i1 = __shfl_sync(0xffffffffu, ri[0], 31);
            int prev_i2 = __shfl_sync(0xffffffffu, ri[1], 31);
            int prev_i3 = __shfl_sync(0xffffffffu, ri[2], 31);
            int prev_d1 = __shfl_sync(0xffffffffu, rd[0], 31);
            int prev_d2 = __shfl_sync(0xffffffffu, rd[1], 31);
            int prev_d3 = __shfl_sync(0xffffffffu, rd[2], 31);

            #pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
                int up_m = __shfl_up_sync(0xffffffffu, rm[tile], 1);
                int up_i = __shfl_up_sync(0xffffffffu, ri[tile], 1);
                int up_d = __shfl_up_sync(0xffffffffu, rd[tile], 1);
                if (tile < n_tiles) {
                    int tile_base = tile << 5;
                    int step = tile_base + lane;
                    bool valid = (step < width);

                    int vm = VAMPIRE_NEG_INF;
                    int vi = VAMPIRE_NEG_INF;
                    if (valid) {
                        int j = start_j + step;
                        if (j >= m) j -= m;

                        int pm_u = rm[tile];
                        int pi_u = ri[tile];
                        int pm_d = VAMPIRE_NEG_INF;
                        int pi_d = VAMPIRE_NEG_INF;
                        int pd_d = VAMPIRE_NEG_INF;
                        if (step > 0) {
                            int tail_m = (tile == 1) ? prev_m1 : ((tile == 2) ? prev_m2 : prev_m3);
                            int tail_i = (tile == 1) ? prev_i1 : ((tile == 2) ? prev_i2 : prev_i3);
                            int tail_d = (tile == 1) ? prev_d1 : ((tile == 2) ? prev_d2 : prev_d3);
                            pm_d = (lane == 0) ? tail_m : up_m;
                            pi_d = (lane == 0) ? tail_i : up_i;
                            pd_d = (lane == 0) ? tail_d : up_d;
                        }

                        int s = base_score_dev(si, s_motif[j], p);
                        int bp = pm_d;
                        if (pi_d > bp) bp = pi_d;
                        if (pd_d > bp) bp = pd_d;
                        vm = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);
                        int km = (step << 2) | 0;
                        if (vm > row_best_s || (vm == row_best_s && km < row_best_key)) {
                            row_best_s = vm; row_best_key = km;
                        }

                        int open_i = pm_u - gap_open;
                        int ext_i = pi_u - gap_extend;
                        vi = (open_i >= ext_i) ? open_i : ext_i;
                        int ki = (step << 2) | 1;
                        if (vi > row_best_s || (vi == row_best_s && ki < row_best_key)) {
                            row_best_s = vi; row_best_key = ki;
                        }
                    }

                    int vm_left = __shfl_up_sync(0xffffffffu, vm, 1);
                    int prev_vm = (lane == 0) ? prev_tile_last_vm : vm_left;
                    prev_tile_last_vm = __shfl_sync(0xffffffffu, vm, 31);

                    int c_s = (!valid)
                        ? I32_NEG_INF
                        : ((step == 0) ? VAMPIRE_NEG_INF : ((prev_vm - gap_open) + step * gap_extend));
                    int pv = c_s;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        int up = __shfl_up_sync(0xffffffffu, pv, off);
                        if (lane >= off && up > pv) pv = up;
                    }
                    int gp = (running_max > pv) ? running_max : pv;
                    int cd = VAMPIRE_NEG_INF;
                    if (valid) {
                        cd = (step == 0) ? VAMPIRE_NEG_INF : (gp - step * gap_extend);
                        if (step > 0) {
                            int kd = (step << 2) | 2;
                            if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                                row_best_s = cd; row_best_key = kd;
                            }
                        }
                    }
                    int remain = width - tile_base;
                    int last_lane = (remain >= 32) ? 31 : (remain - 1);
                    running_max = __shfl_sync(0xffffffffu, gp, last_lane);

                    rm[tile] = vm;
                    ri[tile] = vi;
                    rd[tile] = cd;
                }
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            int o_s = __shfl_down_sync(0xffffffffu, row_best_s, offset);
            int o_k = __shfl_down_sync(0xffffffffu, row_best_key, offset);
            if (o_s > row_best_s || (o_s == row_best_s && o_k < row_best_key)) {
                row_best_s = o_s;
                row_best_key = o_k;
            }
        }
        row_best_s = __shfl_sync(0xffffffffu, row_best_s, 0);
        row_best_key = __shfl_sync(0xffffffffu, row_best_key, 0);

        out_best_s = row_best_s;
        if (row_best_s <= VAMPIRE_NEG_INF) {
            out_best_st = 0;
            out_best_j = start_j;
        } else {
            int step = row_best_key >> 2;
            out_best_st = row_best_key & 3;
            int oj = start_j + step;
            if (oj >= m) oj -= m;
            out_best_j = oj;
        }
        return;
    }

    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        int step = (tile << 5) + lane;
        if (step < width) {
            tmp_bp_m[step] = rm[tile];
            tmp_bp_i[step] = ri[tile];
            tmp_bp_d[step] = rd[tile];
        }
    }
    __syncwarp(0xffffffffu);
    warp_step_compact_band_notrace(
        lane, si, m, width, start_j, prev_start_j, true,
        gap_open, gap_extend, p, s_motif,
        tmp_bp_m, tmp_bp_i, tmp_bp_d,
        tmp_bc_m, tmp_bc_i, tmp_bc_d,
        out_best_s, out_best_j, out_best_st
    );
    __syncwarp(0xffffffffu);
    load_compact_regs_from_smem(lane, width, tmp_bc_m, tmp_bc_i, tmp_bc_d, rm, ri, rd);
}

// Register-fused compact-band cyclic DP step WITH coalesced trace output
// (1 __syncwarp per row, no D-scan reload, no s_tr shared-memory round-trip).
template <bool TRACK_BEST>
__device__ __forceinline__ void warp_step_compact_band_trace(
    int lane,
    s8 si,
    int m,
    int width,
    int start_j,
    int prev_start_j,
    bool prev_is_compact,
    int gap_open,
    int gap_extend,
    const ScoringParamsGpu& p,
    const s8* s_motif,
    const int* prev_m,
    const int* prev_i,
    const int* prev_d,
    int* bc_m,
    int* bc_i,
    int* bc_d,
    u8* out_tr_row,
    int& out_best_s,
    int& out_best_j,
    int& out_best_st
) {
    int delta = start_j - prev_start_j;
    if (delta < 0) delta += m;

    int row_best_s = VAMPIRE_NEG_INF;
    int row_best_key = 0x7fffffff;
    int running_max = I32_NEG_INF;
    int prev_tile_last_vm = VAMPIRE_NEG_INF;
    int n_tiles = (width + 31) >> 5;

    for (int tile = 0; tile < n_tiles; ++tile) {
        int tile_base = tile << 5;
        int step = tile_base + lane;
        bool valid = (step < width);

        int vm = VAMPIRE_NEG_INF;
        int vi = VAMPIRE_NEG_INF;
        u8 packed_mi = 0u;
        if (valid) {
            int j = start_j + step;
            if (j >= m) j -= m;

            int pm_u, pi_u;
            int pm_d, pi_d, pd_d;
            if (prev_is_compact) {
                int u = step + delta;
                if (u >= m) u -= m;
                if (u < width) {
                    pm_u = prev_m[u];
                    pi_u = prev_i[u];
                } else {
                    pm_u = VAMPIRE_NEG_INF;
                    pi_u = VAMPIRE_NEG_INF;
                }
                int d_idx = (u == 0) ? (m - 1) : (u - 1);
                if (d_idx < width) {
                    pm_d = prev_m[d_idx];
                    pi_d = prev_i[d_idx];
                    pd_d = prev_d[d_idx];
                } else {
                    pm_d = VAMPIRE_NEG_INF;
                    pi_d = VAMPIRE_NEG_INF;
                    pd_d = VAMPIRE_NEG_INF;
                }
            } else {
                int prev_j = (j == 0) ? (m - 1) : (j - 1);
                pm_u = prev_m[j];
                pi_u = prev_i[j];
                pm_d = prev_m[prev_j];
                pi_d = prev_i[prev_j];
                pd_d = prev_d[prev_j];
            }

            int s = base_score_dev(si, s_motif[j], p);
            int bp = pm_d;
            u8 bst = 0u;
            if (pi_d > bp) { bp = pi_d; bst = 1u; }
            if (pd_d > bp) { bp = pd_d; bst = 2u; }
            vm = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);
            bc_m[step] = vm;
            if (TRACK_BEST) {
                int km = (step << 2) | 0;
                if (vm > row_best_s || (vm == row_best_s && km < row_best_key)) {
                    row_best_s = vm; row_best_key = km;
                }
            }

            int open_i = pm_u - gap_open;
            int ext_i = pi_u - gap_extend;
            u8 ti;
            if (open_i > ext_i) {
                vi = open_i; ti = 0u;
            } else {
                vi = ext_i; ti = 1u;
            }
            bc_i[step] = vi;
            if (TRACK_BEST) {
                int ki = (step << 2) | 1;
                if (vi > row_best_s || (vi == row_best_s && ki < row_best_key)) {
                    row_best_s = vi; row_best_key = ki;
                }
            }
            packed_mi = pack_trace_dev(bst, ti, 0u);
        }

        if (gap_extend > 0) {
            int vm_left = __shfl_up_sync(0xffffffffu, vm, 1);
            int prev_vm = (lane == 0) ? prev_tile_last_vm : vm_left;
            prev_tile_last_vm = __shfl_sync(0xffffffffu, vm, 31);

            int c_s = (!valid)
                ? I32_NEG_INF
                : ((step == 0) ? VAMPIRE_NEG_INF : ((prev_vm - gap_open) + step * gap_extend));
            int pv = c_s;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int up = __shfl_up_sync(0xffffffffu, pv, off);
                if (lane >= off && up > pv) pv = up;
            }
            int gp = (running_max > pv) ? running_max : pv;
            int left_p = __shfl_up_sync(0xffffffffu, gp, 1);
            int prev_p = (lane == 0) ? running_max : left_p;
            if (valid) {
                int cd = (step == 0) ? VAMPIRE_NEG_INF : (gp - step * gap_extend);
                bc_d[step] = cd;
                u8 td = (step > 0 && c_s <= prev_p) ? 1u : 0u;
                out_tr_row[step] = (u8)(packed_mi | (td << 3));
                if (TRACK_BEST && step > 0) {
                    int kd = (step << 2) | 2;
                    if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                        row_best_s = cd; row_best_key = kd;
                    }
                }
            }
            int remain = width - tile_base;
            int last_lane = (remain >= 32) ? 31 : (remain - 1);
            running_max = __shfl_sync(0xffffffffu, gp, last_lane);
        } else {
            if (valid) {
                out_tr_row[step] = packed_mi;
            }
        }
    }

    if (gap_extend == 0) {
        __syncwarp(0xffffffffu);
        if (lane == 0) {
            bc_d[0] = VAMPIRE_NEG_INF;
            int prev_d_val = VAMPIRE_NEG_INF;
            for (int step = 1; step < width; ++step) {
                int open_d = bc_m[step - 1] - gap_open;
                int ext_d = prev_d_val - gap_extend;
                bool use_open = (open_d > ext_d);
                int cd = use_open ? open_d : ext_d;
                bc_d[step] = cd;
                prev_d_val = cd;
                if (!use_open) {
                    out_tr_row[step] |= (u8)(1u << 3);
                }
                if (TRACK_BEST) {
                    int kd = (step << 2) | 2;
                    if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                        row_best_s = cd; row_best_key = kd;
                    }
                }
            }
        }
    }

    if (TRACK_BEST) {
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            int o_s = __shfl_down_sync(0xffffffffu, row_best_s, offset);
            int o_k = __shfl_down_sync(0xffffffffu, row_best_key, offset);
            if (o_s > row_best_s || (o_s == row_best_s && o_k < row_best_key)) {
                row_best_s = o_s;
                row_best_key = o_k;
            }
        }
        row_best_s = __shfl_sync(0xffffffffu, row_best_s, 0);
        row_best_key = __shfl_sync(0xffffffffu, row_best_key, 0);

        out_best_s = row_best_s;
        if (row_best_s <= VAMPIRE_NEG_INF) {
            out_best_st = 0;
            out_best_j = start_j;
        } else {
            int step = row_best_key >> 2;
            out_best_st = row_best_key & 3;
            int oj = start_j + step;
            if (oj >= m) oj -= m;
            out_best_j = oj;
        }
    }
}

// Register-resident compact-band cyclic DP step WITH trace output (0 smem DP reads/writes &
// 0 __syncwarp on delta==1 and delta==0 paths). Matches `warp_step_compact_band_trace` bit-for-bit;
// assumes `width = 2 * bw + 1 <= 105` (`n_tiles <= 4`) and `width < m`.
template <bool TRACK_BEST>
__device__ __forceinline__ void warp_step_compact_band_reg_trace(
    int lane,
    s8 si,
    int m,
    int width,
    int start_j,
    int prev_start_j,
    int gap_open,
    int gap_extend,
    const ScoringParamsGpu& p,
    const s8* s_motif,
    int (&rm)[4],
    int (&ri)[4],
    int (&rd)[4],
    int* tmp_bp_m,
    int* tmp_bp_i,
    int* tmp_bp_d,
    int* tmp_bc_m,
    int* tmp_bc_i,
    int* tmp_bc_d,
    u8* out_tr_row,
    int& out_best_s,
    int& out_best_j,
    int& out_best_st
) {
    int delta = start_j - prev_start_j;
    if (delta < 0) delta += m;

    if (gap_extend > 0 && (delta == 1 || delta == 0)) {
        int n_tiles = (width + 31) >> 5;
        int row_best_s = VAMPIRE_NEG_INF;
        int row_best_key = 0x7fffffff;
        int running_max = I32_NEG_INF;
        int prev_tile_last_vm = VAMPIRE_NEG_INF;

        if (delta == 1) {
            int next_m0 = __shfl_sync(0xffffffffu, rm[1], 0);
            int next_m1 = __shfl_sync(0xffffffffu, rm[2], 0);
            int next_m2 = __shfl_sync(0xffffffffu, rm[3], 0);
            int next_i0 = __shfl_sync(0xffffffffu, ri[1], 0);
            int next_i1 = __shfl_sync(0xffffffffu, ri[2], 0);
            int next_i2 = __shfl_sync(0xffffffffu, ri[3], 0);

            #pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
                int sh_m = __shfl_down_sync(0xffffffffu, rm[tile], 1);
                int sh_i = __shfl_down_sync(0xffffffffu, ri[tile], 1);
                if (tile < n_tiles) {
                    int tile_base = tile << 5;
                    int step = tile_base + lane;
                    bool valid = (step < width);

                    int vm = VAMPIRE_NEG_INF;
                    int vi = VAMPIRE_NEG_INF;
                    u8 packed_mi = 0u;
                    if (valid) {
                        int j = start_j + step;
                        if (j >= m) j -= m;

                        int pm_d = rm[tile];
                        int pi_d = ri[tile];
                        int pd_d = rd[tile];
                        int head_m = (tile == 0) ? next_m0 : ((tile == 1) ? next_m1 : ((tile == 2) ? next_m2 : VAMPIRE_NEG_INF));
                        int head_i = (tile == 0) ? next_i0 : ((tile == 1) ? next_i1 : ((tile == 2) ? next_i2 : VAMPIRE_NEG_INF));
                        int pm_u = VAMPIRE_NEG_INF;
                        int pi_u = VAMPIRE_NEG_INF;
                        if (step + 1 < width) {
                            pm_u = (lane == 31) ? head_m : sh_m;
                            pi_u = (lane == 31) ? head_i : sh_i;
                        }

                        int s = base_score_dev(si, s_motif[j], p);
                        int bp = pm_d;
                        u8 bst = 0u;
                        if (pi_d > bp) { bp = pi_d; bst = 1u; }
                        if (pd_d > bp) { bp = pd_d; bst = 2u; }
                        vm = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);
                        if (TRACK_BEST) {
                            int km = (step << 2) | 0;
                            if (vm > row_best_s || (vm == row_best_s && km < row_best_key)) {
                                row_best_s = vm; row_best_key = km;
                            }
                        }

                        int open_i = pm_u - gap_open;
                        int ext_i = pi_u - gap_extend;
                        u8 ti;
                        if (open_i > ext_i) {
                            vi = open_i; ti = 0u;
                        } else {
                            vi = ext_i; ti = 1u;
                        }
                        if (TRACK_BEST) {
                            int ki = (step << 2) | 1;
                            if (vi > row_best_s || (vi == row_best_s && ki < row_best_key)) {
                                row_best_s = vi; row_best_key = ki;
                            }
                        }
                        packed_mi = pack_trace_dev(bst, ti, 0u);
                    }

                    int vm_left = __shfl_up_sync(0xffffffffu, vm, 1);
                    int prev_vm = (lane == 0) ? prev_tile_last_vm : vm_left;
                    prev_tile_last_vm = __shfl_sync(0xffffffffu, vm, 31);

                    int c_s = (!valid)
                        ? I32_NEG_INF
                        : ((step == 0) ? VAMPIRE_NEG_INF : ((prev_vm - gap_open) + step * gap_extend));
                    int pv = c_s;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        int up = __shfl_up_sync(0xffffffffu, pv, off);
                        if (lane >= off && up > pv) pv = up;
                    }
                    int gp = (running_max > pv) ? running_max : pv;
                    int left_p = __shfl_up_sync(0xffffffffu, gp, 1);
                    int prev_p = (lane == 0) ? running_max : left_p;
                    int cd = VAMPIRE_NEG_INF;
                    if (valid) {
                        cd = (step == 0) ? VAMPIRE_NEG_INF : (gp - step * gap_extend);
                        u8 td = (step > 0 && c_s <= prev_p) ? 1u : 0u;
                        out_tr_row[step] = (u8)(packed_mi | (td << 3));
                        if (TRACK_BEST && step > 0) {
                            int kd = (step << 2) | 2;
                            if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                                row_best_s = cd; row_best_key = kd;
                            }
                        }
                    }
                    int remain = width - tile_base;
                    int last_lane = (remain >= 32) ? 31 : (remain - 1);
                    running_max = __shfl_sync(0xffffffffu, gp, last_lane);

                    rm[tile] = vm;
                    ri[tile] = vi;
                    rd[tile] = cd;
                }
            }
        } else {
            int prev_m1 = __shfl_sync(0xffffffffu, rm[0], 31);
            int prev_m2 = __shfl_sync(0xffffffffu, rm[1], 31);
            int prev_m3 = __shfl_sync(0xffffffffu, rm[2], 31);
            int prev_i1 = __shfl_sync(0xffffffffu, ri[0], 31);
            int prev_i2 = __shfl_sync(0xffffffffu, ri[1], 31);
            int prev_i3 = __shfl_sync(0xffffffffu, ri[2], 31);
            int prev_d1 = __shfl_sync(0xffffffffu, rd[0], 31);
            int prev_d2 = __shfl_sync(0xffffffffu, rd[1], 31);
            int prev_d3 = __shfl_sync(0xffffffffu, rd[2], 31);

            #pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
                int up_m = __shfl_up_sync(0xffffffffu, rm[tile], 1);
                int up_i = __shfl_up_sync(0xffffffffu, ri[tile], 1);
                int up_d = __shfl_up_sync(0xffffffffu, rd[tile], 1);
                if (tile < n_tiles) {
                    int tile_base = tile << 5;
                    int step = tile_base + lane;
                    bool valid = (step < width);

                    int vm = VAMPIRE_NEG_INF;
                    int vi = VAMPIRE_NEG_INF;
                    u8 packed_mi = 0u;
                    if (valid) {
                        int j = start_j + step;
                        if (j >= m) j -= m;

                        int pm_u = rm[tile];
                        int pi_u = ri[tile];
                        int pm_d = VAMPIRE_NEG_INF;
                        int pi_d = VAMPIRE_NEG_INF;
                        int pd_d = VAMPIRE_NEG_INF;
                        if (step > 0) {
                            int tail_m = (tile == 1) ? prev_m1 : ((tile == 2) ? prev_m2 : prev_m3);
                            int tail_i = (tile == 1) ? prev_i1 : ((tile == 2) ? prev_i2 : prev_i3);
                            int tail_d = (tile == 1) ? prev_d1 : ((tile == 2) ? prev_d2 : prev_d3);
                            pm_d = (lane == 0) ? tail_m : up_m;
                            pi_d = (lane == 0) ? tail_i : up_i;
                            pd_d = (lane == 0) ? tail_d : up_d;
                        }

                        int s = base_score_dev(si, s_motif[j], p);
                        int bp = pm_d;
                        u8 bst = 0u;
                        if (pi_d > bp) { bp = pi_d; bst = 1u; }
                        if (pd_d > bp) { bp = pd_d; bst = 2u; }
                        vm = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);
                        if (TRACK_BEST) {
                            int km = (step << 2) | 0;
                            if (vm > row_best_s || (vm == row_best_s && km < row_best_key)) {
                                row_best_s = vm; row_best_key = km;
                            }
                        }

                        int open_i = pm_u - gap_open;
                        int ext_i = pi_u - gap_extend;
                        u8 ti;
                        if (open_i > ext_i) {
                            vi = open_i; ti = 0u;
                        } else {
                            vi = ext_i; ti = 1u;
                        }
                        if (TRACK_BEST) {
                            int ki = (step << 2) | 1;
                            if (vi > row_best_s || (vi == row_best_s && ki < row_best_key)) {
                                row_best_s = vi; row_best_key = ki;
                            }
                        }
                        packed_mi = pack_trace_dev(bst, ti, 0u);
                    }

                    int vm_left = __shfl_up_sync(0xffffffffu, vm, 1);
                    int prev_vm = (lane == 0) ? prev_tile_last_vm : vm_left;
                    prev_tile_last_vm = __shfl_sync(0xffffffffu, vm, 31);

                    int c_s = (!valid)
                        ? I32_NEG_INF
                        : ((step == 0) ? VAMPIRE_NEG_INF : ((prev_vm - gap_open) + step * gap_extend));
                    int pv = c_s;
                    #pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        int up = __shfl_up_sync(0xffffffffu, pv, off);
                        if (lane >= off && up > pv) pv = up;
                    }
                    int gp = (running_max > pv) ? running_max : pv;
                    int left_p = __shfl_up_sync(0xffffffffu, gp, 1);
                    int prev_p = (lane == 0) ? running_max : left_p;
                    int cd = VAMPIRE_NEG_INF;
                    if (valid) {
                        cd = (step == 0) ? VAMPIRE_NEG_INF : (gp - step * gap_extend);
                        u8 td = (step > 0 && c_s <= prev_p) ? 1u : 0u;
                        out_tr_row[step] = (u8)(packed_mi | (td << 3));
                        if (TRACK_BEST && step > 0) {
                            int kd = (step << 2) | 2;
                            if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                                row_best_s = cd; row_best_key = kd;
                            }
                        }
                    }
                    int remain = width - tile_base;
                    int last_lane = (remain >= 32) ? 31 : (remain - 1);
                    running_max = __shfl_sync(0xffffffffu, gp, last_lane);

                    rm[tile] = vm;
                    ri[tile] = vi;
                    rd[tile] = cd;
                }
            }
        }

        if (TRACK_BEST) {
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                int o_s = __shfl_down_sync(0xffffffffu, row_best_s, offset);
                int o_k = __shfl_down_sync(0xffffffffu, row_best_key, offset);
                if (o_s > row_best_s || (o_s == row_best_s && o_k < row_best_key)) {
                    row_best_s = o_s;
                    row_best_key = o_k;
                }
            }
            row_best_s = __shfl_sync(0xffffffffu, row_best_s, 0);
            row_best_key = __shfl_sync(0xffffffffu, row_best_key, 0);

            out_best_s = row_best_s;
            if (row_best_s <= VAMPIRE_NEG_INF) {
                out_best_st = 0;
                out_best_j = start_j;
            } else {
                int step = row_best_key >> 2;
                out_best_st = row_best_key & 3;
                int oj = start_j + step;
                if (oj >= m) oj -= m;
                out_best_j = oj;
            }
        }
        return;
    }

    #pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        int step = (tile << 5) + lane;
        if (step < width) {
            tmp_bp_m[step] = rm[tile];
            tmp_bp_i[step] = ri[tile];
            tmp_bp_d[step] = rd[tile];
        }
    }
    __syncwarp(0xffffffffu);
    warp_step_compact_band_trace<TRACK_BEST>(
        lane, si, m, width, start_j, prev_start_j, true,
        gap_open, gap_extend, p, s_motif,
        tmp_bp_m, tmp_bp_i, tmp_bp_d,
        tmp_bc_m, tmp_bc_i, tmp_bc_d,
        out_tr_row,
        out_best_s, out_best_j, out_best_st
    );
    __syncwarp(0xffffffffu);
    load_compact_regs_from_smem(lane, width, tmp_bc_m, tmp_bc_i, tmp_bc_d, rm, ri, rd);
}

__device__ __forceinline__ void band_lock_thresholds_dev(
    const ScoringParamsGpu& p,
    int& lock_gain,
    int& unlock_drop
) {
    int ms = (p.match_score > 1) ? p.match_score : 1;
    int mm = (p.mismatch_penalty > 1) ? p.mismatch_penalty : 1;
    int ge = (p.gap_extend_penalty > 1) ? p.gap_extend_penalty : 1;
    lock_gain = 10 * ms;
    int d_null_x4 = 3 * mm - ms;
    if (4 * ge < d_null_x4) d_null_x4 = 4 * ge;
    if (d_null_x4 < 2 * ms) d_null_x4 = 2 * ms;
    unlock_drop = 5 * d_null_x4;
    if (unlock_drop < lock_gain) unlock_drop = lock_gain;
}

__device__ __forceinline__ void warp_unpack_compact_to_full_smem(
    int lane,
    int m,
    int width,
    int prev_start_j,
    bool& reg_active,
    bool& prev_is_compact,
    const int (&rm)[4],
    const int (&ri)[4],
    const int (&rd)[4],
    int*& prev_m,
    int*& prev_i,
    int*& prev_d,
    int*& curr_m,
    int*& curr_i,
    int*& curr_d,
    int* bp_m,
    int* bp_i,
    int* bp_d
) {
    if (reg_active) {
        save_compact_regs_to_row(lane, m, width, prev_start_j, rm, ri, rd, prev_m);
        __syncwarp(0xffffffffu);
        reg_active = false;
        prev_is_compact = false;
    } else if (prev_is_compact) {
        int* dst_m = (bp_m == prev_m) ? curr_m : prev_m;
        int* dst_i = dst_m + m;
        int* dst_d = dst_i + m;
        for (int j = lane; j < 3 * m; j += 32) {
            dst_m[j] = VAMPIRE_NEG_INF;
        }
        __syncwarp(0xffffffffu);
        for (int step = lane; step < width; step += 32) {
            int j = prev_start_j + step;
            if (j >= m) j -= m;
            dst_m[j] = bp_m[step];
            dst_i[j] = bp_i[step];
            dst_d[j] = bp_d[step];
        }
        __syncwarp(0xffffffffu);
        if (dst_m != prev_m) {
            curr_m = prev_m; curr_i = prev_i; curr_d = prev_d;
            prev_m = dst_m; prev_i = dst_i; prev_d = dst_d;
        }
        prev_is_compact = false;
    }
}

__device__ __forceinline__ int warp_forward_2row_smem(
    int lane,
    const s8* seq,
    u32 n,
    int m,
    int bw,
    bool reverse_seq,
    const ScoringParamsGpu& p,
    int* prev_m,
    int* prev_i,
    int* prev_d,
    int* curr_m,
    int* curr_i,
    int* curr_d,
    const s8* s_motif,
    int& out_best_j,
    int& out_best_st
) {
    for (int j = lane; j < m; j += 32) {
        prev_m[j] = 0;
        prev_i[j] = VAMPIRE_NEG_INF;
        prev_d[j] = VAMPIRE_NEG_INF;
    }
    __syncwarp(0xffffffffu);

    int best_s = 0;
    int min_s = 0;
    int band_peak_s = 0;
    u32 unlocked_rows = 0u;
    int width = (bw > 0) ? (2 * bw + 1) : m;
    bool band_enabled = (bw > 0) && (width < m);
    bool locked = !band_enabled;
    int lock_gain = 0, unlock_drop = 0;
    band_lock_thresholds_dev(p, lock_gain, unlock_drop);
    int best_j = 0;
    int best_st = 0;
    int run_len = 0;
    s8 prev_si = -128;
    int prev1_start_j = -1;
    int prev2_start_j = -1;
    bool prev_is_compact = false;
    bool reg_active = false;
    bool can_reg = (bw > 0 && bw <= 52 && width < m);
    int rm[4], ri[4], rd[4];
    int prev_start_j = 0;
    int* bp_m = nullptr;
    int* bp_i = nullptr;
    int* bp_d = nullptr;
    int* bc_m = nullptr;
    int* bc_i = nullptr;
    int* bc_d = nullptr;

    int cached_s = 0;
    for (u32 i = 0; i < n; ++i) {
        if ((i & 31u) == 0u) {
            u32 idx = i + (u32)lane;
            cached_s = (idx < n) ? (int)(reverse_seq ? seq[n - 1u - idx] : seq[idx]) : 0;
        }
        s8 si = (s8)__shfl_sync(0xffffffffu, cached_s, (int)(i & 31u));
        if (i > 0u && si == prev_si && si >= 0) {
            run_len += 1;
        } else {
            run_len = 1;
        }
        prev_si = si;

        int gap_open, gap_extend;
        scaled_gap_at_dev(run_len, p, gap_open, gap_extend);

        if (!locked && band_enabled && (int)unlocked_rows >= BAND_WARMUP_ROWS
            && ((i64)best_s - (i64)min_s >= (i64)lock_gain || (int)unlocked_rows >= MAX_UNBANDED_LOCK_ROWS))
        {
            locked = true;
            band_peak_s = best_s;
        }
        bool use_full = (!band_enabled) || (!locked);
        int center_j = best_j + 1;
        if (center_j >= m) center_j = 0;
        int rs = 0, rj = 0, rst = 0, cur_sj = -1;
        bool need_sync = true;
        if (use_full) {
            if (prev_is_compact) {
                warp_unpack_compact_to_full_smem(
                    lane, m, width, prev_start_j,
                    reg_active, prev_is_compact, rm, ri, rd,
                    prev_m, prev_i, prev_d, curr_m, curr_i, curr_d,
                    bp_m, bp_i, bp_d
                );
            }
            warp_step_dp_row_notrace(
                lane, si, m, gap_open, gap_extend, p, s_motif,
                prev_m, prev_i, prev_d, curr_m, curr_i, curr_d,
                true, center_j, bw, prev2_start_j,
                rs, rj, rst, cur_sj
            );
            int* tmp_m = prev_m; prev_m = curr_m; curr_m = tmp_m;
            int* tmp_i = prev_i; prev_i = curr_i; curr_i = tmp_i;
            int* tmp_d = prev_d; prev_d = curr_d; curr_d = tmp_d;
        } else {
            int start_j = (center_j >= bw) ? (center_j - bw) : (center_j + m - bw);
            if (!prev_is_compact) {
                int* out_m = curr_m;
                int* out_i = curr_m + width;
                int* out_d = curr_m + 2 * width;
                warp_step_compact_band_notrace(
                    lane, si, m, width, start_j, 0, false,
                    gap_open, gap_extend, p, s_motif,
                    prev_m, prev_i, prev_d,
                    out_m, out_i, out_d,
                    rs, rj, rst
                );
                bp_m = out_m; bp_i = out_i; bp_d = out_d;
                bc_m = prev_m; bc_i = prev_m + width; bc_d = prev_m + 2 * width;
                prev_is_compact = true;
                if (can_reg) {
                    __syncwarp(0xffffffffu);
                    load_compact_regs_from_smem(lane, width, bp_m, bp_i, bp_d, rm, ri, rd);
                    reg_active = true;
                    need_sync = false;
                }
            } else if (reg_active) {
                warp_step_compact_band_reg_notrace(
                    lane, si, m, width, start_j, prev_start_j,
                    gap_open, gap_extend, p, s_motif,
                    rm, ri, rd,
                    bp_m, bp_i, bp_d, bc_m, bc_i, bc_d,
                    rs, rj, rst
                );
                need_sync = false;
            } else {
                warp_step_compact_band_notrace(
                    lane, si, m, width, start_j, prev_start_j, true,
                    gap_open, gap_extend, p, s_motif,
                    bp_m, bp_i, bp_d,
                    bc_m, bc_i, bc_d,
                    rs, rj, rst
                );
                int* t_m = bp_m; bp_m = bc_m; bc_m = t_m;
                int* t_i = bp_i; bp_i = bc_i; bc_i = t_i;
                int* t_d = bp_d; bp_d = bc_d; bc_d = t_d;
            }
            prev_start_j = start_j;
        }
        best_s = rs;
        if (locked) {
            if (rs > band_peak_s) {
                band_peak_s = rs;
            } else if (band_enabled && ((i64)band_peak_s - (i64)rs) >= (i64)unlock_drop) {
                locked = false;
                min_s = rs;
                unlocked_rows = 0u;
            }
        } else {
            unlocked_rows += 1u;
            if (rs < min_s) min_s = rs;
        }
        best_j = rj;
        best_st = rst;
        prev2_start_j = prev1_start_j;
        prev1_start_j = cur_sj;
        if (need_sync) __syncwarp(0xffffffffu);
    }

    out_best_j = best_j;
    out_best_st = best_st;
    return best_s;
}

// Kernel 4: Batched 2-row cyclic forward DP scoring (`scan` phase 1 / seed / extend evaluation),
// bit-for-bit equivalent to `dp.rs:132-393` (both unbanded and dynamic narrow-band modes).
extern "C" __global__ void cyclic_dp_forward_2row_batch_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const ForwardTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu p_strict,
    ScoringParamsGpu p_relaxed,
    ForwardResultGpu* __restrict__ results
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    ForwardTaskDesc desc = tasks[t];
    ScoringParamsGpu p = (desc.is_relaxed != 0u) ? p_relaxed : p_strict;
    u32 n = desc.seq_len;
    int m = (int)desc.motif_len;
    if (n == 0u || m <= 0) {
        if (lane == 0) {
            results[t] = {0, 0u, 0u};
        }
        return;
    }

    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;
    int* prev_m = s_warp;
    int* prev_i = prev_m + m;
    int* prev_d = prev_i + m;
    int* curr_m = prev_d + m;
    int* curr_i = curr_m + m;
    int* curr_d = curr_i + m;
    s8* s_motif = (s8*)(curr_d + m);

    const s8* seq = seqs + desc.seq_off;
    const s8* motif = motifs + desc.motif_off;

    for (int j = lane; j < m; j += 32) {
        s_motif[j] = motif[j];
    }
    __syncwarp(0xffffffffu);

    int best_j = 0;
    int best_st = 0;
    int best_s = warp_forward_2row_smem(
        lane, seq, n, m, (int)desc.band_half_width, desc.reverse_seq != 0u, p,
        prev_m, prev_i, prev_d, curr_m, curr_i, curr_d, s_motif, best_j, best_st
    );

    if (lane == 0) {
        ForwardResultGpu res;
        res.score = best_s;
        res.end_j = (u32)best_j;
        res.end_state = (u32)best_st;
        results[t] = res;
    }
}

// Kernel 5: Parallel Levenshtein distance for cyclic edit distance candidate shifts (`lb <= 1024`).
// Uses dynamic shared memory `(blockDim.x * (max_lb + 1))` u16 row buffer so registers never spill!
extern "C" __global__ void cyclic_edit_dist_batch_kernel(
    const u8* __restrict__ motifs_raw,
    const EditDistCandidate* __restrict__ cands,
    u32 num_cands,
    u32 row_stride_u16,
    u32* __restrict__ pair_best_dist
) {
    extern __shared__ u16 dp_smem[];
    u32 cid = blockIdx.x * blockDim.x + threadIdx.x;
    if (cid >= num_cands) return;

    EditDistCandidate c = cands[cid];
    const u8* aa = motifs_raw + c.a_off; // doubled length >= la + la
    const u8* bb = motifs_raw + c.b_off;
    u32 la = c.la;
    u32 lb = c.lb;
    const u8* rot = aa + c.shift_r;

    if (la == 0u) {
        atomicMin(&pair_best_dist[c.pair_idx], lb);
        return;
    }
    if (lb == 0u) {
        atomicMin(&pair_best_dist[c.pair_idx], la);
        return;
    }

    u16* row = dp_smem + (u64)threadIdx.x * (u64)row_stride_u16;
    for (u32 j = 0u; j <= lb; ++j) {
        row[j] = (u16)j;
    }
    for (u32 i = 0u; i < la; ++i) {
        u16 prev = (u16)i;
        row[0] = (u16)(i + 1u);
        u8 ca = rot[i];
        for (u32 j = 1u; j <= lb; ++j) {
            u16 tmp = row[j];
            if (ca == bb[j - 1u]) {
                row[j] = prev;
            } else {
                u16 m = prev;
                if (tmp < m) m = tmp;
                if (row[j - 1u] < m) m = row[j - 1u];
                row[j] = (u16)(1u + m);
            }
            prev = tmp;
        }
    }
    atomicMin(&pair_best_dist[c.pair_idx], (u32)row[lb]);
}

// Kernel 6: Resumable batched X-drop border extension (forward & reverse), matching
// `dp.rs:extend_border_xdrop` & `extend_border_xdrop_rev` bit-for-bit.
extern "C" __global__ void extend_border_xdrop_batch_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const ExtendTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    u32 state_dp_stride_ints, // e.g. 3 * MAX_GPU_MOTIF_LEN
    ScoringParamsGpu p,
    int* __restrict__ state_dp,
    ExtendStateGpu* __restrict__ states
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    ExtendTaskDesc desc = tasks[t];
    u32 n = desc.seq_len;
    int m = (int)desc.motif_len;
    if (n == 0u || m <= 0) {
        return;
    }

    bool do_save = (desc.save_state & 1u) != 0u;
    bool compact_smem = (desc.save_state & 2u) != 0u;
    int bw = (int)desc.band_half_width;
    int width = (bw > 0) ? (2 * bw + 1) : m;
    bool band_enabled = (bw > 0) && (width < m);
    int lock_gain = 0, unlock_drop = 0;
    band_lock_thresholds_dev(p, lock_gain, unlock_drop);

    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;
    int* prev_m = s_warp;
    int* prev_i = prev_m + m;
    int* prev_d = prev_i + m;
    int* curr_m = prev_d + m;
    int* curr_i = curr_m + m;
    int* curr_d = curr_i + m;
    s8* s_motif = compact_smem ? (s8*)(s_warp + 6 * width) : (s8*)(curr_d + m);

    const s8* seq = seqs + desc.seq_off;
    const s8* motif = motifs + desc.motif_off;
    int* my_dp = state_dp + (u64)desc.state_dp_slot * (u64)state_dp_stride_ints;

    ExtendStateGpu st_local;
    if (desc.resume_flag) {
        st_local = states[t];
        if (!band_enabled) st_local.locked = 1u;
        st_local.rows_done = 0u;
        if (st_local.stopped) return;
        if (compact_smem) {
            for (int j = lane; j < m; j += 32) {
                s_motif[j] = motif[j];
            }
        } else {
            for (int j = lane; j < m; j += 32) {
                prev_m[j] = my_dp[j];
                prev_i[j] = my_dp[m + j];
                prev_d[j] = my_dp[2 * m + j];
                s_motif[j] = motif[j];
            }
        }
    } else {
        st_local.peak_pos = desc.anchor_end;
        st_local.cur_s = 0;
        st_local.min_s = 0;
        st_local.anchor_score = 0;
        st_local.peak_score = VAMPIRE_NEG_INF;
        st_local.min_after = 0x7fffffff;
        st_local.row_best_j = 0;
        st_local.run_len = 1;
        st_local.prev_si = -128;
        st_local.locked = band_enabled ? 0u : 1u;
        st_local.stopped = 0u;
        st_local.band_peak_s = 0;
        st_local.unlocked_rows = 0u;
        st_local.rows_done = 0u;
        st_local._pad0 = 0u;
        st_local._pad1 = 0u;
        for (int j = lane; j < m; j += 32) {
            prev_m[j] = 0;
            prev_i[j] = VAMPIRE_NEG_INF;
            prev_d[j] = VAMPIRE_NEG_INF;
            s_motif[j] = motif[j];
        }
    }
    __syncwarp(0xffffffffu);

    bool unlocked_early = false;
    u32 completed_rows = 0u;
    int prev1_start_j = -1;
    int prev2_start_j = -1;
    bool prev_is_compact = false;
    bool reg_active = false;
    bool can_reg = (bw > 0 && bw <= 52 && width < m);
    int rm[4], ri[4], rd[4];
    int prev_start_j = 0;
    int* bp_m = compact_smem ? s_warp : nullptr;
    int* bp_i = compact_smem ? (s_warp + width) : nullptr;
    int* bp_d = compact_smem ? (s_warp + 2 * width) : nullptr;
    int* bc_m = compact_smem ? (s_warp + 3 * width) : nullptr;
    int* bc_i = compact_smem ? (s_warp + 4 * width) : nullptr;
    int* bc_d = compact_smem ? (s_warp + 5 * width) : nullptr;

    int cached_s = 0;
    for (u32 li = 0u; li < n; ++li) {
        if ((li & 31u) == 0u) {
            u32 idx = li + (u32)lane;
            cached_s = (idx < n) ? (int)(desc.reverse_seq ? seq[n - 1u - idx] : seq[idx]) : 0;
        }
        s8 si = (s8)__shfl_sync(0xffffffffu, cached_s, (int)(li & 31u));
        u32 gi = desc.global_row_off + li;
        if (gi > 0u && si == (s8)st_local.prev_si && si >= 0) {
            st_local.run_len += 1;
        } else {
            st_local.run_len = 1;
        }
        st_local.prev_si = (int)si;

        int gap_open, gap_extend;
        scaled_gap_at_dev(st_local.run_len, p, gap_open, gap_extend);

        if (!st_local.locked && band_enabled && (int)st_local.unlocked_rows >= BAND_WARMUP_ROWS
            && ((i64)st_local.cur_s - (i64)st_local.min_s >= (i64)lock_gain
                || (int)st_local.unlocked_rows >= MAX_UNBANDED_LOCK_ROWS))
        {
            st_local.locked = 1u;
            st_local.band_peak_s = st_local.cur_s;
        }
        bool use_full = (!compact_smem) && ((!band_enabled) || (!st_local.locked));
        int center = st_local.row_best_j + 1;
        if (center >= m) center = 0;

        int rs = 0, rj = 0, rst = 0, cur_sj = -1;
        bool swap_after = true;
        bool need_sync = true;
        if (use_full) {
            if (prev_is_compact) {
                warp_unpack_compact_to_full_smem(
                    lane, m, width, prev_start_j,
                    reg_active, prev_is_compact, rm, ri, rd,
                    prev_m, prev_i, prev_d, curr_m, curr_i, curr_d,
                    bp_m, bp_i, bp_d
                );
            }
            warp_step_dp_row_notrace(
                lane, si, m, gap_open, gap_extend, p, s_motif,
                prev_m, prev_i, prev_d, curr_m, curr_i, curr_d,
                true, center, bw, prev2_start_j, rs, rj, rst, cur_sj
            );
        } else {
            int start_j = (center >= bw) ? (center - bw) : (center + m - bw);
            if (compact_smem) {
                if (!prev_is_compact) {
                    warp_step_compact_band_notrace(
                        lane, si, m, width, start_j, 0, false,
                        gap_open, gap_extend, p, s_motif,
                        my_dp, my_dp + m, my_dp + 2 * m,
                        bc_m, bc_i, bc_d,
                        rs, rj, rst
                    );
                    prev_is_compact = true;
                } else if (reg_active) {
                    warp_step_compact_band_reg_notrace(
                        lane, si, m, width, start_j, prev_start_j,
                        gap_open, gap_extend, p, s_motif,
                        rm, ri, rd,
                        bp_m, bp_i, bp_d, bc_m, bc_i, bc_d,
                        rs, rj, rst
                    );
                    swap_after = false;
                    need_sync = false;
                } else {
                    warp_step_compact_band_notrace(
                        lane, si, m, width, start_j, prev_start_j, true,
                        gap_open, gap_extend, p, s_motif,
                        bp_m, bp_i, bp_d,
                        bc_m, bc_i, bc_d,
                        rs, rj, rst
                    );
                }
            } else if (!prev_is_compact) {
                int* out_m = curr_m;
                int* out_i = curr_m + width;
                int* out_d = curr_m + 2 * width;
                warp_step_compact_band_notrace(
                    lane, si, m, width, start_j, 0, false,
                    gap_open, gap_extend, p, s_motif,
                    prev_m, prev_i, prev_d,
                    out_m, out_i, out_d,
                    rs, rj, rst
                );
                bp_m = out_m; bp_i = out_i; bp_d = out_d;
                bc_m = prev_m; bc_i = prev_m + width; bc_d = prev_m + 2 * width;
                prev_is_compact = true;
                swap_after = false;
            } else if (reg_active) {
                warp_step_compact_band_reg_notrace(
                    lane, si, m, width, start_j, prev_start_j,
                    gap_open, gap_extend, p, s_motif,
                    rm, ri, rd,
                    bp_m, bp_i, bp_d, bc_m, bc_i, bc_d,
                    rs, rj, rst
                );
                swap_after = false;
                need_sync = false;
            } else {
                warp_step_compact_band_notrace(
                    lane, si, m, width, start_j, prev_start_j, true,
                    gap_open, gap_extend, p, s_motif,
                    bp_m, bp_i, bp_d,
                    bc_m, bc_i, bc_d,
                    rs, rj, rst
                );
            }
            prev_start_j = start_j;
        }
        st_local.cur_s = rs;
        if (st_local.locked) {
            if (rs > st_local.band_peak_s) {
                st_local.band_peak_s = rs;
            } else if (band_enabled
                && ((i64)st_local.band_peak_s - (i64)rs) >= (i64)unlock_drop)
            {
                st_local.locked = 0u;
                st_local.min_s = rs;
                st_local.unlocked_rows = 0u;
            }
        } else {
            st_local.unlocked_rows += 1u;
            if (rs < st_local.min_s) st_local.min_s = rs;
        }
        st_local.row_best_j = rj;
        prev2_start_j = prev1_start_j;
        prev1_start_j = cur_sj;

        u32 pos_1based = gi + 1u;
        if (pos_1based == desc.anchor_end) {
            st_local.anchor_score = rs;
            st_local.peak_score = rs;
            st_local.peak_pos = desc.anchor_end;
            st_local.min_after = rs;
        } else if (pos_1based > desc.anchor_end) {
            if (rs < st_local.min_after) st_local.min_after = rs;
            if (rs > st_local.peak_score) {
                st_local.peak_score = rs;
                st_local.peak_pos = pos_1based;
            } else if ((st_local.peak_score - rs > desc.x_drop)
                || ((pos_1based - st_local.peak_pos) > desc.max_stagnant))
            {
                st_local.stopped = 1u;
                completed_rows = li + 1u;
                break;
            }
        }

        if (use_full) {
            int* tmp_m = prev_m; prev_m = curr_m; curr_m = tmp_m;
            int* tmp_i = prev_i; prev_i = curr_i; curr_i = tmp_i;
            int* tmp_d = prev_d; prev_d = curr_d; curr_d = tmp_d;
        } else if (swap_after) {
            int* t_m = bp_m; bp_m = bc_m; bc_m = t_m;
            int* t_i = bp_i; bp_i = bc_i; bc_i = t_i;
            int* t_d = bp_d; bp_d = bc_d; bc_d = t_d;
        }
        if (need_sync) __syncwarp(0xffffffffu);
        completed_rows = li + 1u;
        if (compact_smem && st_local.locked == 0u) {
            unlocked_early = true;
            break;
        }
        if (prev_is_compact && !reg_active && can_reg) {
            load_compact_regs_from_smem(lane, width, bp_m, bp_i, bp_d, rm, ri, rd);
            reg_active = true;
        }
    }

    if (!st_local.stopped && (do_save || unlocked_early)) {
        if (reg_active) {
            save_compact_regs_to_row(lane, m, width, prev_start_j, rm, ri, rd, my_dp);
        } else if (prev_is_compact) {
            for (int j = lane; j < 3 * m; j += 32) {
                my_dp[j] = VAMPIRE_NEG_INF;
            }
            __syncwarp(0xffffffffu);
            for (int step = lane; step < width; step += 32) {
                int j = prev_start_j + step;
                if (j >= m) j -= m;
                my_dp[j] = bp_m[step];
                my_dp[m + j] = bp_i[step];
                my_dp[2 * m + j] = bp_d[step];
            }
        } else {
            for (int j = lane; j < m; j += 32) {
                my_dp[j] = prev_m[j];
                my_dp[m + j] = prev_i[j];
                my_dp[2 * m + j] = prev_d[j];
            }
        }
    }
    if (lane == 0) {
        st_local.rows_done = completed_rows;
        states[t] = st_local;
    }
}

// Kernel 7a: Batched 1-iteration consensus motif refinement DP fill (`dp.rs:refine_motif_cyclic_opts`).
extern "C" __global__ void refine_motif_cyclic_fill_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const RefineTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu p_strict,
    ScoringParamsGpu p_relaxed,
    u8* __restrict__ trace_buf,
    u16* __restrict__ row_starts,
    RefineEndMeta* __restrict__ metas
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    RefineTaskDesc desc = tasks[t];
    ScoringParamsGpu p = (desc.is_relaxed != 0u) ? p_relaxed : p_strict;
    u32 n = desc.seq_len;
    int m = (int)desc.motif_len;
    if (n == 0u || m <= 0) {
        if (lane == 0) metas[t] = {n, 0u, 0u, 0u};
        return;
    }

    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;
    int* prev_m = s_warp;
    int* prev_i = prev_m + m;
    int* prev_d = prev_i + m;
    int* curr_m = prev_d + m;
    int* curr_i = curr_m + m;
    int* curr_d = curr_i + m;
    s8* s_motif = (s8*)(curr_d + m);
    u8* s_tr = (u8*)(s_motif + m);

    const s8* seq = seqs + desc.seq_off;
    const s8* motif = motifs + desc.motif_off;
    u8* trace = trace_buf + desc.trace_off;
    u16* my_rstarts = row_starts + desc.row_start_off;

    for (int j = lane; j < m; j += 32) {
        prev_m[j] = 0;
        prev_i[j] = VAMPIRE_NEG_INF;
        prev_d[j] = VAMPIRE_NEG_INF;
        s_motif[j] = motif[j];
    }
    __syncwarp(0xffffffffu);

    int bw = (int)desc.band_half_width;
    bool band_enabled = (bw > 0 && (2 * bw + 1) < m);
    int band_width = band_enabled ? (2 * bw + 1) : 0;
    u32 warmup_cap = band_enabled ? ((n < (u32)MAX_UNBANDED_LOCK_ROWS) ? n : (u32)MAX_UNBANDED_LOCK_ROWS) : n;

    u32 locked_row = n;
    int cur_best_s = 0;
    int min_s = 0;
    int best_j = 0;
    int best_st = 0;
    int run_len = 1;
    s8 prev_si = -128;
    bool prev_is_compact = false;
    bool reg_active = false;
    bool can_reg = (band_enabled && bw <= 52);
    int rm[4], ri[4], rd[4];
    int prev_start_j = 0;
    int* bp_m = nullptr;
    int* bp_i = nullptr;
    int* bp_d = nullptr;
    int* bc_m = nullptr;
    int* bc_i = nullptr;
    int* bc_d = nullptr;

    int cached_s = 0;
    for (u32 i = 0u; i < n; ++i) {
        if ((i & 31u) == 0u) {
            u32 idx = i + (u32)lane;
            cached_s = (idx < n) ? (int)seq[idx] : 0;
        }
        s8 si = (s8)__shfl_sync(0xffffffffu, cached_s, (int)(i & 31u));
        if (i > 0u && si == prev_si && si >= 0) {
            run_len += 1;
        } else {
            run_len = 1;
        }
        prev_si = si;

        int gap_open, gap_extend;
        scaled_gap_at_dev(run_len, p, gap_open, gap_extend);

        if (band_enabled && locked_row == n && (int)i >= BAND_WARMUP_ROWS
            && (cur_best_s - min_s >= 20 || (int)i >= MAX_UNBANDED_LOCK_ROWS))
        {
            locked_row = i;
        }
        bool is_banded = (band_enabled && i >= locked_row);

        int row_best_s = VAMPIRE_NEG_INF;
        int row_best_key = 0x7fffffff;

        if (!is_banded) {
            for (int j = lane; j < m; j += 32) {
                int prev_j = (j == 0) ? (m - 1) : (j - 1);
                int s = base_score_dev(si, s_motif[j], p);
                int bp = prev_m[prev_j];
                u8 bst = 0u;
                if (prev_i[prev_j] > bp) { bp = prev_i[prev_j]; bst = 1u; }
                if (prev_d[prev_j] > bp) { bp = prev_d[prev_j]; bst = 2u; }
                curr_m[j] = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);

                int open_i = prev_m[j] - gap_open;
                int ext_i = prev_i[j] - gap_extend;
                u8 ti;
                if (open_i > ext_i) {
                    curr_i[j] = open_i; ti = 0u;
                } else {
                    curr_i[j] = ext_i; ti = 1u;
                }
                s_tr[j] = pack_trace_dev(bst, ti, 0u);
            }
            __syncwarp(0xffffffffu);
            warp_cyclic_d_relax<true, true>(lane, m, gap_open, gap_extend, curr_m, curr_d, s_tr);

            u64 row_off = (u64)i * (u64)m;
            for (int j = lane; j < m; j += 32) {
                trace[row_off + (u64)j] = s_tr[j];
                // Exact full-mode tie-break from `dp.rs:884-900`: (score DESC, j ASC, state ASC)
                int cm = curr_m[j];
                int km = (j << 2) | 0;
                if (cm > row_best_s || (cm == row_best_s && km < row_best_key)) {
                    row_best_s = cm; row_best_key = km;
                }
                int ci = curr_i[j];
                int ki = (j << 2) | 1;
                if (ci > row_best_s || (ci == row_best_s && ki < row_best_key)) {
                    row_best_s = ci; row_best_key = ki;
                }
                int cd = curr_d[j];
                int kd = (j << 2) | 2;
                if (cd > row_best_s || (cd == row_best_s && kd < row_best_key)) {
                    row_best_s = cd; row_best_key = kd;
                }
            }

            for (int offset = 16; offset > 0; offset >>= 1) {
                int o_s = __shfl_down_sync(0xffffffffu, row_best_s, offset);
                int o_k = __shfl_down_sync(0xffffffffu, row_best_key, offset);
                if (o_s > row_best_s || (o_s == row_best_s && o_k < row_best_key)) {
                    row_best_s = o_s;
                    row_best_key = o_k;
                }
            }
            row_best_s = __shfl_sync(0xffffffffu, row_best_s, 0);
            row_best_key = __shfl_sync(0xffffffffu, row_best_key, 0);

            cur_best_s = row_best_s;
            if (row_best_s < min_s) min_s = row_best_s;
            if (row_best_s <= VAMPIRE_NEG_INF) {
                best_j = 0; best_st = 0;
            } else {
                best_j = row_best_key >> 2;
                best_st = row_best_key & 3;
            }

            int* tmp_m = prev_m; prev_m = curr_m; curr_m = tmp_m;
            int* tmp_i = prev_i; prev_i = curr_i; curr_i = tmp_i;
            int* tmp_d = prev_d; prev_d = curr_d; curr_d = tmp_d;
        } else {
            int center_j = best_j + 1;
            if (center_j >= m) center_j = 0;
            int start_j = (center_j >= bw) ? (center_j - bw) : (center_j + m - bw);
            if (lane == 0) my_rstarts[i] = (u16)start_j;

            u64 boff = (u64)warmup_cap * (u64)m + (u64)(i - locked_row) * (u64)band_width;
            u8* out_tr_row = trace + boff;
            int rs = 0, rj = 0, rst = 0;
            bool need_sync = true;
            if (!prev_is_compact) {
                int* out_m = curr_m;
                int* out_i = curr_m + band_width;
                int* out_d = curr_m + 2 * band_width;
                warp_step_compact_band_trace<true>(
                    lane, si, m, band_width, start_j, 0, false,
                    gap_open, gap_extend, p, s_motif,
                    prev_m, prev_i, prev_d,
                    out_m, out_i, out_d,
                    out_tr_row,
                    rs, rj, rst
                );
                bp_m = out_m; bp_i = out_i; bp_d = out_d;
                bc_m = prev_m; bc_i = prev_m + band_width; bc_d = prev_m + 2 * band_width;
                prev_is_compact = true;
                if (can_reg) {
                    __syncwarp(0xffffffffu);
                    load_compact_regs_from_smem(lane, band_width, bp_m, bp_i, bp_d, rm, ri, rd);
                    reg_active = true;
                    need_sync = false;
                }
            } else if (reg_active) {
                warp_step_compact_band_reg_trace<true>(
                    lane, si, m, band_width, start_j, prev_start_j,
                    gap_open, gap_extend, p, s_motif,
                    rm, ri, rd,
                    bp_m, bp_i, bp_d, bc_m, bc_i, bc_d,
                    out_tr_row,
                    rs, rj, rst
                );
                need_sync = false;
            } else {
                warp_step_compact_band_trace<true>(
                    lane, si, m, band_width, start_j, prev_start_j, true,
                    gap_open, gap_extend, p, s_motif,
                    bp_m, bp_i, bp_d,
                    bc_m, bc_i, bc_d,
                    out_tr_row,
                    rs, rj, rst
                );
                int* t_m = bp_m; bp_m = bc_m; bc_m = t_m;
                int* t_i = bp_i; bp_i = bc_i; bc_i = t_i;
                int* t_d = bp_d; bp_d = bc_d; bc_d = t_d;
            }
            prev_start_j = start_j;
            cur_best_s = rs;
            if (rs < min_s) min_s = rs;
            best_j = rj;
            best_st = rst;
            if (need_sync) {
                __syncwarp(0xffffffffu);
            }
        }
        if (!is_banded) {
            __syncwarp(0xffffffffu);
        }
    }

    if (lane == 0) {
        RefineEndMeta meta;
        meta.locked_row = locked_row;
        meta.best_j = (u32)best_j;
        meta.best_st = (u32)best_st;
        meta.warmup_rows = warmup_cap;
        metas[t] = meta;
    }
}

// Kernel 7b: On-device traceback + per-column consensus base extraction (`dp.rs:914-1000`).
// Shared memory per warp: `9 * max_m` u16s (~18 KB max for m=1024).
extern "C" __global__ void refine_motif_cyclic_consensus_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const RefineTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    const u8* __restrict__ trace_buf,
    const u16* __restrict__ row_starts,
    const RefineEndMeta* __restrict__ metas,
    s8* __restrict__ out_motifs,
    u32* __restrict__ out_lens
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    RefineTaskDesc desc = tasks[t];
    u32 n = desc.seq_len;
    int m = (int)desc.motif_len;
    if (n == 0u || m <= 0) {
        if (lane == 0) out_lens[desc.out_len_idx] = 0u;
        return;
    }

    int* s_warp_i = smem + (u64)warp_id * (u64)smem_stride_ints;
    int zero_ints = (m * 9 + 1) >> 1;
    for (int i = lane; i < zero_ints; i += 32) {
        s_warp_i[i] = 0;
    }
    __syncwarp(0xffffffffu);

    u16* s_warp = (u16*)s_warp_i;
    u16* s_prof = s_warp;          // m * 5 u16s [A,C,G,T,D]
    u16* s_ins = s_prof + m * 5;   // m * 4 u16s [A,C,G,T]

    if (lane == 0) {
        RefineEndMeta meta = metas[t];
        const s8* seq = seqs + desc.seq_off;
        const s8* motif = motifs + desc.motif_off;
        const u8* trace = trace_buf + desc.trace_off;
        const u16* my_rstarts = row_starts + desc.row_start_off;

        int bw = (int)desc.band_half_width;
        bool band_enabled = (bw > 0 && (2 * bw + 1) < m);
        int band_width = band_enabled ? (2 * bw + 1) : 0;

        u32 i = n;
        int j = (int)meta.best_j;
        u8 st = (u8)meta.best_st;

        while (i > 0u) {
            u32 row_idx = i - 1u;
            bool is_band_row = (band_enabled && row_idx >= meta.locked_row);
            u8 tr;
            if (is_band_row) {
                int step = (j + m - (int)my_rstarts[row_idx]) % m;
                u64 boff = (u64)meta.warmup_rows * (u64)m
                    + (u64)(row_idx - meta.locked_row) * (u64)band_width
                    + (u64)step;
                tr = trace[boff];
            } else {
                tr = trace[(u64)row_idx * (u64)m + (u64)j];
            }

            if (st == 0u) {
                s8 b = seq[row_idx];
                if (b >= 0 && b <= 3) {
                    s_prof[j * 5 + (int)b] += 1u;
                }
                i -= 1u;
                j = (j == 0) ? (m - 1) : (j - 1);
                st = tr & 3u;
            } else if (st == 1u) {
                s8 b = seq[row_idx];
                if (b >= 0 && b <= 3) {
                    s_ins[j * 4 + (int)b] += 1u;
                }
                i -= 1u;
                st = ((tr >> 2) & 1u);
            } else {
                s_prof[j * 5 + 4] += 1u;
                j = (j == 0) ? (m - 1) : (j - 1);
                st = ((tr >> 3) & 1u) ? 2u : 0u;
            }
        }

        s8* dst = out_motifs + desc.out_motif_off;
        u32 out_len = 0u;
        for (int col = 0; col < m; ++col) {
            u16* c = &s_prof[col * 5];
            int best_base = 0;
            int best_cnt = (int)c[0];
            for (int b = 1; b < 5; ++b) {
                if ((int)c[b] > best_cnt) {
                    best_cnt = (int)c[b];
                    best_base = b;
                }
            }
            if (best_base < 4 && best_cnt > 0) {
                dst[out_len++] = (s8)best_base;
            } else if (best_base == 4) {
                int sum_acgt = (int)c[0] + (int)c[1] + (int)c[2] + (int)c[3];
                if (sum_acgt == 0 && c[4] == 0u) {
                    dst[out_len++] = motif[col];
                }
            } else {
                dst[out_len++] = motif[col];
            }

            int col_total = (int)c[0] + (int)c[1] + (int)c[2] + (int)c[3] + (int)c[4];
            if (col_total >= 2) {
                u16* ic = &s_ins[col * 4];
                int ins_total = (int)ic[0] + (int)ic[1] + (int)ic[2] + (int)ic[3];
                if (ins_total * 2 > col_total) {
                    int best_ins = 0;
                    for (int b = 1; b < 4; ++b) {
                        if (ic[b] > ic[best_ins]) best_ins = b;
                    }
                    dst[out_len++] = (s8)best_ins;
                }
            }
        }
        out_lens[desc.out_len_idx] = out_len;
    }
}

// Kernel 8a: Batched Checkpoint Phase 3 forward pass (bsize = 512, matching `dp.rs:1056-1121`).
extern "C" __global__ void checkpoint_align_forward_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const CheckpointTaskDesc* __restrict__ tasks,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu p,
    int* __restrict__ ckpt_buf,
    u16* __restrict__ row_centers,
    CheckpointAlignMeta* __restrict__ metas
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    CheckpointTaskDesc desc = tasks[t];
    u32 n = desc.seq_len;
    int m = (int)desc.motif_len;
    if (n == 0u || m <= 0) {
        if (lane == 0) metas[t] = {0, 0u, 0u, n, 0u, 0u, 0u, 0u};
        return;
    }

    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;
    int* prev_m = s_warp;
    int* prev_i = prev_m + m;
    int* prev_d = prev_i + m;
    int* curr_m = prev_d + m;
    int* curr_i = curr_m + m;
    int* curr_d = curr_i + m;
    s8* s_motif = (s8*)(curr_d + m);

    const s8* seq = seqs + desc.seq_off;
    const s8* motif = motifs + desc.motif_off;
    int* my_ckpt = ckpt_buf + desc.ckpt_off;
    u16* my_centers = row_centers + desc.centers_off;

    for (int j = lane; j < m; j += 32) {
        prev_m[j] = 0;
        prev_i[j] = VAMPIRE_NEG_INF;
        prev_d[j] = VAMPIRE_NEG_INF;
        s_motif[j] = motif[j];
    }
    __syncwarp(0xffffffffu);

    int bw = (int)desc.band_half_width;
    int width = (bw > 0) ? (2 * bw + 1) : m;
    bool band_enabled = (bw > 0) && (width < m);
    bool locked = !band_enabled;
    int lock_gain = 0, unlock_drop = 0;
    band_lock_thresholds_dev(p, lock_gain, unlock_drop);
    int best_s = 0;
    int min_s = 0;
    int band_peak_s = 0;
    u32 unlocked_rows = 0u;
    u32 last_unbanded_end = 0u;
    int best_j = 0;
    int best_st = 0;
    int run_len = 1;
    s8 prev_si = -128;
    int prev1_start_j = -1;
    int prev2_start_j = -1;
    bool prev_is_compact = false;
    bool reg_active = false;
    bool can_reg = (bw > 0 && bw <= 52 && width < m);
    int rm[4], ri[4], rd[4];
    int prev_start_j = 0;
    int* bp_m = nullptr;
    int* bp_i = nullptr;
    int* bp_d = nullptr;
    int* bc_m = nullptr;
    int* bc_i = nullptr;
    int* bc_d = nullptr;

    int cached_s = 0;
    for (u32 i = 0u; i < n; ++i) {
        if ((i & 511u) == 0u) {
            u32 blk = i >> 9;
            u64 off = (u64)blk * 3ULL * (u64)m;
            if (reg_active) {
                save_compact_regs_to_row(lane, m, width, prev_start_j, rm, ri, rd, my_ckpt + off);
                __syncwarp(0xffffffffu);
            } else if (prev_is_compact) {
                for (int j = lane; j < 3 * m; j += 32) {
                    my_ckpt[off + (u64)j] = VAMPIRE_NEG_INF;
                }
                __syncwarp(0xffffffffu);
                for (int step = lane; step < width; step += 32) {
                    int j = prev_start_j + step;
                    if (j >= m) j -= m;
                    my_ckpt[off + (u64)j] = bp_m[step];
                    my_ckpt[off + (u64)m + (u64)j] = bp_i[step];
                    my_ckpt[off + 2ULL * (u64)m + (u64)j] = bp_d[step];
                }
                __syncwarp(0xffffffffu);
            } else {
                for (int j = lane; j < m; j += 32) {
                    my_ckpt[off + (u64)j] = prev_m[j];
                    my_ckpt[off + (u64)m + (u64)j] = prev_i[j];
                    my_ckpt[off + 2ULL * (u64)m + (u64)j] = prev_d[j];
                }
            }
        }
        if ((i & 31u) == 0u) {
            u32 idx = i + (u32)lane;
            cached_s = (idx < n) ? (int)seq[idx] : 0;
        }
        s8 si = (s8)__shfl_sync(0xffffffffu, cached_s, (int)(i & 31u));
        if (i > 0u && si == prev_si && si >= 0) {
            run_len += 1;
        } else {
            run_len = 1;
        }
        prev_si = si;

        int gap_open, gap_extend;
        scaled_gap_at_dev(run_len, p, gap_open, gap_extend);

        if (!locked && band_enabled && (int)unlocked_rows >= BAND_WARMUP_ROWS
            && ((i64)best_s - (i64)min_s >= (i64)lock_gain || (int)unlocked_rows >= MAX_UNBANDED_LOCK_ROWS))
        {
            locked = true;
            band_peak_s = best_s;
        }
        bool use_full = (!band_enabled) || (!locked);
        if (use_full) last_unbanded_end = i + 1u;
        int center = best_j + 1;
        if (center >= m) center = 0;
        if (lane == 0) {
            my_centers[i] = (u16)(center | (use_full ? 0x8000u : 0));
        }

        int rs = 0, rj = 0, rst = 0, cur_sj = -1;
        bool need_sync = true;
        if (use_full) {
            if (prev_is_compact) {
                warp_unpack_compact_to_full_smem(
                    lane, m, width, prev_start_j,
                    reg_active, prev_is_compact, rm, ri, rd,
                    prev_m, prev_i, prev_d, curr_m, curr_i, curr_d,
                    bp_m, bp_i, bp_d
                );
            }
            warp_step_dp_row_notrace(
                lane, si, m, gap_open, gap_extend, p, s_motif,
                prev_m, prev_i, prev_d, curr_m, curr_i, curr_d,
                true, center, bw, prev2_start_j, rs, rj, rst, cur_sj
            );
            int* tmp_m = prev_m; prev_m = curr_m; curr_m = tmp_m;
            int* tmp_i = prev_i; prev_i = curr_i; curr_i = tmp_i;
            int* tmp_d = prev_d; prev_d = curr_d; curr_d = tmp_d;
        } else {
            int start_j = (center >= bw) ? (center - bw) : (center + m - bw);
            if (!prev_is_compact) {
                int* out_m = curr_m;
                int* out_i = curr_m + width;
                int* out_d = curr_m + 2 * width;
                warp_step_compact_band_notrace(
                    lane, si, m, width, start_j, 0, false,
                    gap_open, gap_extend, p, s_motif,
                    prev_m, prev_i, prev_d,
                    out_m, out_i, out_d,
                    rs, rj, rst
                );
                bp_m = out_m; bp_i = out_i; bp_d = out_d;
                bc_m = prev_m; bc_i = prev_m + width; bc_d = prev_m + 2 * width;
                prev_is_compact = true;
                if (can_reg) {
                    __syncwarp(0xffffffffu);
                    load_compact_regs_from_smem(lane, width, bp_m, bp_i, bp_d, rm, ri, rd);
                    reg_active = true;
                    need_sync = false;
                }
            } else if (reg_active) {
                warp_step_compact_band_reg_notrace(
                    lane, si, m, width, start_j, prev_start_j,
                    gap_open, gap_extend, p, s_motif,
                    rm, ri, rd,
                    bp_m, bp_i, bp_d, bc_m, bc_i, bc_d,
                    rs, rj, rst
                );
                need_sync = false;
            } else {
                warp_step_compact_band_notrace(
                    lane, si, m, width, start_j, prev_start_j, true,
                    gap_open, gap_extend, p, s_motif,
                    bp_m, bp_i, bp_d,
                    bc_m, bc_i, bc_d,
                    rs, rj, rst
                );
                int* t_m = bp_m; bp_m = bc_m; bc_m = t_m;
                int* t_i = bp_i; bp_i = bc_i; bc_i = t_i;
                int* t_d = bp_d; bp_d = bc_d; bc_d = t_d;
            }
            prev_start_j = start_j;
        }
        best_s = rs;
        if (locked) {
            if (rs > band_peak_s) {
                band_peak_s = rs;
            } else if (band_enabled && ((i64)band_peak_s - (i64)rs) >= (i64)unlock_drop) {
                locked = false;
                min_s = rs;
                unlocked_rows = 0u;
            }
        } else {
            unlocked_rows += 1u;
            if (rs < min_s) min_s = rs;
        }
        best_j = rj;
        best_st = rst;
        prev2_start_j = prev1_start_j;
        prev1_start_j = cur_sj;
        if (need_sync) __syncwarp(0xffffffffu);
    }

    if (lane == 0) {
        CheckpointAlignMeta meta;
        meta.score = best_s;
        meta.best_j = (u32)best_j;
        meta.best_st = (u32)best_st;
        meta.locked_row = last_unbanded_end;
        meta.cur_j = (u32)best_j;
        meta.cur_st = (u32)best_st;
        meta.ops_written = 0u;
        meta.overflow = 0u;
        metas[t] = meta;
    }
}

// Kernel 8b: Multi-block parallel recomputation of 512-row trace blocks from Pass-1 checkpoints.
// Replays `W` independent blocks concurrently across SMs (`dp.rs:1138-1297`).
extern "C" __global__ void checkpoint_block_trace_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const CheckpointTaskDesc* __restrict__ tasks,
    const int* __restrict__ ckpt_buf,
    const u16* __restrict__ row_centers,
    const CheckpointAlignMeta* __restrict__ metas,
    const CheckpointBlockJob* __restrict__ jobs,
    u32 num_jobs,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu p,
    u8* __restrict__ wave_trace_buf
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 job_id = blockIdx.x * warps_per_block + warp_id;
    if (job_id >= num_jobs) return;

    CheckpointBlockJob job = jobs[job_id];
    CheckpointTaskDesc desc = tasks[job.task_idx];
    (void)metas;

    u32 n = desc.seq_len;
    int m = (int)desc.motif_len;
    u32 row_start = job.blk_idx << 9;
    u32 row_end = row_start + 512u;
    if (row_end > n) row_end = n;
    u32 blen = row_end - row_start;
    if (blen == 0u || m <= 0) return;

    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;

    const s8* seq = seqs + desc.seq_off;
    const s8* motif = motifs + desc.motif_off;
    const int* my_ckpt = ckpt_buf + desc.ckpt_off + (u64)job.blk_idx * 3ULL * (u64)m;
    const u16* my_centers = row_centers + desc.centers_off;
    u8* out_tr = wave_trace_buf + job.trace_off;

    int bw = (int)desc.band_half_width;
    // Recover exact homopolymer run_len entering row_start (backward O(run) <= ~100 bytes scan)
    int run_len = 0;
    s8 prev_si = -128;
    if (row_start > 0u) {
        s8 b_prev = seq[row_start - 1u];
        prev_si = b_prev;
        if (b_prev >= 0) {
            run_len = 1;
            u32 k = row_start - 1u;
            while (k > 0u && seq[k - 1u] == b_prev) {
                run_len += 1;
                k -= 1u;
                if (run_len >= 4096) break; // saturation clamp
            }
        } else {
            run_len = 1;
        }
    }

    if (job.is_banded_blk == 2u) {
        int width = 2 * bw + 1;
        int* bp_m = s_warp;
        int* bp_i = bp_m + width;
        int* bp_d = bp_i + width;
        int* bc_m = bp_d + width;
        int* bc_i = bc_m + width;
        int* bc_d = bc_i + width;
        s8* s_motif = (s8*)(bc_d + width);

        for (int j = lane; j < m; j += 32) {
            s_motif[j] = motif[j];
        }
        __syncwarp(0xffffffffu);

        int rm[4], ri[4], rd[4];
        int prev_start_j = 0;
        int cached_s = 0;
        for (u32 li = 0u; li < blen; ++li) {
            if ((li & 31u) == 0u) {
                u32 gi_l = row_start + li + (u32)lane;
                cached_s = (gi_l < row_end) ? (int)seq[gi_l] : 0;
            }
            s8 si = (s8)__shfl_sync(0xffffffffu, cached_s, (int)(li & 31u));
            u32 gi = row_start + li;
            if (gi > 0u && si == prev_si && si >= 0) {
                run_len += 1;
            } else {
                run_len = 1;
            }
            prev_si = si;

            int gap_open, gap_extend;
            scaled_gap_at_dev(run_len, p, gap_open, gap_extend);

            int rc = (int)(my_centers[gi] & 0x7FFFu);
            int start_j = (rc >= bw) ? (rc - bw) : (rc + m - bw);
            u8* tr_row = out_tr + (u64)li * (u64)job.row_stride;
            int dummy_s = 0, dummy_j = 0, dummy_st = 0;
            if (li == 0u) {
                warp_step_compact_band_trace<false>(
                    lane, si, m, width, start_j, 0, false,
                    gap_open, gap_extend, p, s_motif,
                    my_ckpt, my_ckpt + m, my_ckpt + 2 * m,
                    bp_m, bp_i, bp_d,
                    tr_row,
                    dummy_s, dummy_j, dummy_st
                );
                __syncwarp(0xffffffffu);
                load_compact_regs_from_smem(lane, width, bp_m, bp_i, bp_d, rm, ri, rd);
            } else {
                warp_step_compact_band_reg_trace<false>(
                    lane, si, m, width, start_j, prev_start_j,
                    gap_open, gap_extend, p, s_motif,
                    rm, ri, rd,
                    bp_m, bp_i, bp_d, bc_m, bc_i, bc_d,
                    tr_row,
                    dummy_s, dummy_j, dummy_st
                );
            }
            prev_start_j = start_j;
        }
        return;
    }

    int* prev_m = s_warp;
    int* prev_i = prev_m + m;
    int* prev_d = prev_i + m;
    int* curr_m = prev_d + m;
    int* curr_i = curr_m + m;
    int* curr_d = curr_i + m;
    s8* s_motif = (s8*)(curr_d + m);
    u8* s_tr = (u8*)(s_motif + m);

    for (int j = lane; j < m; j += 32) {
        prev_m[j] = my_ckpt[j];
        prev_i[j] = my_ckpt[m + j];
        prev_d[j] = my_ckpt[2 * m + j];
        s_motif[j] = motif[j];
    }
    __syncwarp(0xffffffffu);

    int prev1_start_j = -1;
    int prev2_start_j = -1;
    bool prev_tr_banded = false;
    int prev_tr_start_j = 0;

    int cached_s = 0;
    for (u32 li = 0u; li < blen; ++li) {
        if ((li & 31u) == 0u) {
            u32 gi_l = row_start + li + (u32)lane;
            cached_s = (gi_l < row_end) ? (int)seq[gi_l] : 0;
        }
        s8 si = (s8)__shfl_sync(0xffffffffu, cached_s, (int)(li & 31u));
        u32 gi = row_start + li;
        if (gi > 0u && si == prev_si && si >= 0) {
            run_len += 1;
        } else {
            run_len = 1;
        }
        prev_si = si;

        int gap_open, gap_extend;
        scaled_gap_at_dev(run_len, p, gap_open, gap_extend);

        bool is_banded = (bw > 0) && ((my_centers[gi] & 0x8000u) == 0u) && ((2 * bw + 1) < m);
        u64 off = (u64)li * (u64)m;
        int cur_sj = -1;

        if (!is_banded) {
            for (int j = lane; j < m; j += 32) {
                int prev_j = (j == 0) ? (m - 1) : (j - 1);
                int s = base_score_dev(si, s_motif[j], p);
                int bp = prev_m[prev_j];
                u8 bst = 0u;
                if (prev_i[prev_j] > bp) { bp = prev_i[prev_j]; bst = 1u; }
                if (prev_d[prev_j] > bp) { bp = prev_d[prev_j]; bst = 2u; }
                curr_m[j] = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);

                int open_i = prev_m[j] - gap_open;
                int ext_i = prev_i[j] - gap_extend;
                u8 ti;
                if (open_i > ext_i) {
                    curr_i[j] = open_i; ti = 0u;
                } else {
                    curr_i[j] = ext_i; ti = 1u;
                }
                s_tr[j] = pack_trace_dev(bst, ti, 0u);
            }
            __syncwarp(0xffffffffu);
            warp_cyclic_d_relax<true, true>(lane, m, gap_open, gap_extend, curr_m, curr_d, s_tr);
            for (int j = lane; j < m; j += 32) {
                out_tr[off + (u64)j] = s_tr[j];
            }
            prev_tr_banded = false;
        } else {
            int rc = (int)(my_centers[gi] & 0x7FFFu);
            int start_j = (rc >= bw) ? (rc - bw) : (rc + m - bw);
            int width = 2 * bw + 1;
            cur_sj = start_j;
            if (prev2_start_j < 0) {
                for (int j = lane; j < m; j += 32) {
                    curr_m[j] = VAMPIRE_NEG_INF;
                    curr_i[j] = VAMPIRE_NEG_INF;
                    curr_d[j] = VAMPIRE_NEG_INF;
                }
            } else {
                for (int step = lane; step < width; step += 32) {
                    int j = prev2_start_j + step;
                    if (j >= m) j -= m;
                    curr_m[j] = VAMPIRE_NEG_INF;
                    curr_i[j] = VAMPIRE_NEG_INF;
                    curr_d[j] = VAMPIRE_NEG_INF;
                }
            }
            if (!job.is_banded_blk) {
                if (!prev_tr_banded) {
                    for (int j = lane; j < m; j += 32) {
                        s_tr[j] = 0u;
                    }
                } else {
                    for (int step = lane; step < width; step += 32) {
                        int j = prev_tr_start_j + step;
                        if (j >= m) j -= m;
                        s_tr[j] = 0u;
                    }
                }
            }
            __syncwarp(0xffffffffu);
            prev_tr_banded = true;
            prev_tr_start_j = start_j;

            for (int step = lane; step < width; step += 32) {
                int j = start_j + step;
                if (j >= m) j -= m;
                int prev_j = (j == 0) ? (m - 1) : (j - 1);
                int s = base_score_dev(si, s_motif[j], p);
                int bp = prev_m[prev_j];
                u8 bst = 0u;
                if (prev_i[prev_j] > bp) { bp = prev_i[prev_j]; bst = 1u; }
                if (prev_d[prev_j] > bp) { bp = prev_d[prev_j]; bst = 2u; }
                curr_m[j] = (bp <= VAMPIRE_NEG_INF / 2) ? VAMPIRE_NEG_INF : (bp + s);

                int open_i = prev_m[j] - gap_open;
                int ext_i = prev_i[j] - gap_extend;
                u8 ti;
                if (open_i > ext_i) {
                    curr_i[j] = open_i; ti = 0u;
                } else {
                    curr_i[j] = ext_i; ti = 1u;
                }
                u8 packed = pack_trace_dev(bst, ti, 0u);
                if (job.is_banded_blk) {
                    s_tr[step] = packed;
                } else {
                    s_tr[j] = packed;
                }
            }
            __syncwarp(0xffffffffu);
            if (job.is_banded_blk) {
                warp_banded_d_scan<true, true, true>(
                    lane, m, start_j, width, gap_open, gap_extend, curr_m, curr_d, s_tr
                );
                u64 boff = (u64)li * (u64)job.row_stride;
                for (int step = lane; step < width; step += 32) {
                    out_tr[boff + (u64)step] = s_tr[step];
                }
            } else {
                warp_banded_d_scan<true, false, true>(
                    lane, m, start_j, width, gap_open, gap_extend, curr_m, curr_d, s_tr
                );
                for (int j = lane; j < m; j += 32) {
                    out_tr[off + (u64)j] = s_tr[j];
                }
            }
        }

        int* tmp_m = prev_m; prev_m = curr_m; curr_m = tmp_m;
        int* tmp_i = prev_i; prev_i = curr_i; curr_i = tmp_i;
        int* tmp_d = prev_d; prev_d = curr_d; curr_d = tmp_d;
        prev2_start_j = prev1_start_j;
        prev1_start_j = cur_sj;
        __syncwarp(0xffffffffu);
    }
}

// Kernel 8c: Walk backward across filled checkpoint blocks for one wave and append 2-bit ops.
// Launch with grid_x = num_tasks, block_x = 32 so each active task occupies its own SM.
extern "C" __global__ void checkpoint_giant_traceback_kernel(
    const s8* __restrict__ seqs,
    const s8* __restrict__ motifs,
    const CheckpointTaskDesc* __restrict__ tasks,
    const u16* __restrict__ row_centers,
    u32 num_tasks,
    const CheckpointBlockJob* __restrict__ jobs,
    const u32* __restrict__ task_job_starts,
    const u32* __restrict__ task_job_counts,
    const u8* __restrict__ wave_trace_buf,
    CheckpointAlignMeta* __restrict__ metas,
    u8* __restrict__ ops_out
) {
    if (threadIdx.x != 0u) return;
    u32 t = blockIdx.x;
    if (t >= num_tasks) return;

    u32 j_cnt = task_job_counts[t];
    if (j_cnt == 0u) return;

    CheckpointAlignMeta meta = metas[t];
    if (meta.overflow) return;

    CheckpointTaskDesc desc = tasks[t];
    u32 n = desc.seq_len;
    u32 m = desc.motif_len;
    const s8* seq = seqs + desc.seq_off;
    const s8* motif = motifs + desc.motif_off;
    const u16* my_centers = row_centers + desc.centers_off;
    int bw = (int)desc.band_half_width;
    u8* my_ops = ops_out + desc.ops_out_off;

    u32 cur_j = meta.cur_j;
    u32 cur_st = meta.cur_st;
    u32 ops_used = meta.ops_written;
    u32 byte_pos = ops_used >> 2;
    u32 lane_op = ops_used & 3u;
    u8 cur_byte = (lane_op != 0u) ? (u8)(my_ops[byte_pos] & (u8)((1u << (lane_op << 1)) - 1u)) : 0u;
    u32 j_start = task_job_starts[t];

    for (u32 k = 0u; k < j_cnt; ++k) {
        CheckpointBlockJob job = jobs[j_start + k];
        u32 row_start = job.blk_idx << 9;
        u32 row_end = row_start + 512u;
        if (row_end > n) row_end = n;
        u32 li = row_end - row_start;
        const u8* tr_blk = wave_trace_buf + job.trace_off;

        while (li > 0u) {
            if (ops_used >= desc.ops_cap) {
                meta.overflow = 1u;
                break;
            }
            u32 gi = row_start + li - 1u;
            u8 tr;
            if (job.is_banded_blk) {
                int rc = (int)(__ldg(&my_centers[gi]) & 0x7FFFu);
                int start_j = (rc >= bw) ? (rc - bw) : (rc + (int)m - bw);
                int step = (int)cur_j - start_j;
                if (step < 0) step += (int)m;
                tr = __ldg(&tr_blk[(u64)(li - 1u) * (u64)job.row_stride + (u64)step]);
            } else {
                tr = __ldg(&tr_blk[(u64)(li - 1u) * (u64)m + (u64)cur_j]);
            }

            u8 code;
            if (cur_st == 0u) {
                s8 sr = __ldg(&seq[gi]);
                s8 mc = __ldg(&motif[cur_j]);
                code = (sr >= 0 && mc >= 0 && sr == mc) ? 0u : 1u;
                li -= 1u;
                cur_j = (cur_j == 0u) ? (m - 1u) : (cur_j - 1u);
                cur_st = (u32)(tr & 3u);
            } else if (cur_st == 1u) {
                code = 2u;
                li -= 1u;
                cur_st = (u32)((tr >> 2) & 1u);
            } else {
                code = 3u;
                cur_j = (cur_j == 0u) ? (m - 1u) : (cur_j - 1u);
                cur_st = ((tr >> 3) & 1u) ? 2u : 0u;
            }
            cur_byte |= (u8)(code << (lane_op << 1));
            ops_used += 1u;
            lane_op += 1u;
            if (lane_op == 4u) {
                my_ops[byte_pos] = cur_byte;
                byte_pos += 1u;
                lane_op = 0u;
                cur_byte = 0u;
            }
        }
        if (meta.overflow) break;
    }
    if (lane_op != 0u) {
        my_ops[byte_pos] = cur_byte;
    }

    meta.cur_j = cur_j;
    meta.cur_st = cur_st;
    meta.ops_written = ops_used;
    metas[t] = meta;
}

// Kernel 9a: Seed-parallel Phase-0 evaluator (`SeedStrict + lazy SeedRelaxed`), 1 warp per seed job.
extern "C" __global__ void phase0_eval_seed_kernel(
    const s8* __restrict__ seqs,
    const Phase0SeedJob* __restrict__ jobs,
    u32 num_jobs,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu p_strict,
    ScoringParamsGpu p_relaxed,
    Phase0SeedOut* __restrict__ seed_out
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 j_idx = blockIdx.x * warps_per_block + warp_id;
    if (j_idx >= num_jobs) return;

    u64 core_off = jobs[j_idx].core_off;
    u32 core_len = jobs[j_idx].core_len;
    int p = (int)jobs[j_idx].period;
    int seed_bw = (int)jobs[j_idx].seed_bw;
    u32 off = jobs[j_idx].off;

    if (p <= 0 || core_len < (u32)p) {
        if (lane == 0) {
            seed_out[j_idx] = {0.0, 0.0, 0, 0u};
        }
        return;
    }

    u32 loc_s = (off > (u32)p) ? (off - (u32)p) : 0u;
    u32 loc_e = off + 2u * (u32)p;
    if (loc_e > core_len) loc_e = core_len;
    u32 loc_len = (loc_e > loc_s) ? (loc_e - loc_s) : 0u;
    u32 tail_len = (loc_len > (u32)p) ? (loc_len - (u32)p) : 0u;

    if (tail_len == 0u) {
        if (lane == 0) {
            seed_out[j_idx] = {0.0, 0.0, 0, 0u};
        }
        return;
    }

    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;
    int* prev_m = s_warp;
    int* prev_i = prev_m + p;
    int* prev_d = prev_i + p;
    int* curr_m = prev_d + p;
    int* curr_i = curr_m + p;
    int* curr_d = curr_i + p;
    s8* s_motif = (s8*)(curr_d + p);

    const s8* core = seqs + core_off;
    const s8* cand = core + off;
    for (int j = lane; j < p; j += 32) {
        s_motif[j] = cand[j];
    }
    __syncwarp(0xffffffffu);

    int dummy_j = 0, dummy_st = 0;
    int strict_raw = warp_forward_2row_smem(
        lane, core + loc_s, loc_len, p, seed_bw, false, p_strict,
        prev_m, prev_i, prev_d, curr_m, curr_i, curr_d, s_motif, dummy_j, dummy_st
    );
    double ss = (double)(strict_raw - p_strict.match_score * p) / (double)tail_len;
    double rs = ss;
    if (ss < 0.8 * (double)p_strict.match_score) {
        int relax_raw = warp_forward_2row_smem(
            lane, core + loc_s, loc_len, p, seed_bw, false, p_relaxed,
            prev_m, prev_i, prev_d, curr_m, curr_i, curr_d, s_motif, dummy_j, dummy_st
        );
        rs = (double)(relax_raw - p_relaxed.match_score * p) / (double)tail_len;
    }

    if (lane == 0) {
        seed_out[j_idx] = {ss, rs, strict_raw, 1u};
    }
}

// Kernel 9b: Phase-0 argmax + early reject + KMP fold + ShortSeed + fast_path_ok, 1 warp per span task.
extern "C" __global__ void phase0_finalize_kernel(
    const s8* __restrict__ seqs,
    const Phase0TaskDesc* __restrict__ tasks,
    const Phase0SeedOut* __restrict__ seed_out,
    u32 num_tasks,
    u32 warps_per_block,
    u32 smem_stride_ints,
    ScoringParamsGpu p_strict,
    Phase0ResultGpu* __restrict__ results
) {
    extern __shared__ int smem[];
    u32 warp_id = threadIdx.x >> 5;
    int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= warps_per_block) return;

    u32 t = blockIdx.x * warps_per_block + warp_id;
    if (t >= num_tasks) return;

    u64 win_off = tasks[t].win_off;
    u32 win_len = tasks[t].win_len;
    u32 core_rel_start = tasks[t].core_rel_start;
    u32 core_len = tasks[t].core_len;
    int p = (int)tasks[t].period;
    u32 seed_base = tasks[t].seed_base;
    u32 n_seeds = tasks[t].n_seeds;
    u32 fold = tasks[t].fold;

    if (p <= 0 || win_len == 0u || core_len < (u32)p || n_seeds == 0u) {
        if (lane == 0) {
            results[t] = {0u, 0u, 0, (u32)p};
        }
        return;
    }
    if (n_seeds > 6u) n_seeds = 6u;

    bool has_best = false;
    u32 best_off = tasks[t].seed_offsets[0];
    double best_norm_score = 0.0;
    double best_relaxed_norm = 0.0;
    int best_strict_raw = 0;
    bool best_has_strict_raw = false;

    for (u32 si = 0u; si < n_seeds; ++si) {
        Phase0SeedOut so = seed_out[seed_base + si];
        u32 off = tasks[t].seed_offsets[si];
        if (!has_best
            || so.ss > best_norm_score + 1e-9
            || (fabs(so.ss - best_norm_score) <= 1e-9 && so.rs > best_relaxed_norm)) {
            has_best = true;
            best_norm_score = so.ss;
            best_relaxed_norm = so.rs;
            best_off = off;
            best_strict_raw = so.strict_raw;
            best_has_strict_raw = (so.has_strict != 0u);
        }
    }

    if (best_norm_score < 0.0 && best_relaxed_norm < 0.55) {
        if (lane == 0) {
            results[t] = {0u, best_off, 0, (u32)p};
        }
        return;
    }

    const s8* win = seqs + win_off;
    const s8* core = win + core_rel_start;

    int* s_warp = smem + (u64)warp_id * (u64)smem_stride_ints;
    int* prev_m = s_warp;
    int* prev_i = prev_m + p;
    int* prev_d = prev_i + p;
    int* curr_m = prev_d + p;
    int* curr_i = curr_m + p;
    int* curr_d = curr_i + p;
    s8* s_motif = (s8*)(curr_d + p);

    u32 seed_pos = core_rel_start + best_off;
    u32 raw_ls = (seed_pos > 2u * (u32)p) ? (seed_pos - 2u * (u32)p) : 0u;
    u32 raw_le = seed_pos + 3u * (u32)p;
    if (raw_le > win_len) raw_le = win_len;
    u32 local_s = core_rel_start;
    u32 local_e = core_rel_start + core_len;
    if (raw_le > raw_ls && (raw_le - raw_ls) >= (u32)p) {
        local_s = raw_ls;
        local_e = raw_le;
    }

    u32 raw_ss = (seed_pos > (u32)p) ? (seed_pos - (u32)p) : 0u;
    u32 raw_se = seed_pos + 2u * (u32)p;
    if (raw_se > win_len) raw_se = win_len;
    u32 short_s = local_s;
    u32 short_e = local_e;
    if (raw_se > raw_ss && (raw_se - raw_ss) >= (u32)p) {
        short_s = raw_ss;
        short_e = raw_se;
    }

    const s8* best_cand = core + best_off;
    for (int j = lane; j < p; j += 32) {
        s_motif[j] = best_cand[j];
    }
    __syncwarp(0xffffffffu);

    int seed_cand_len = p;
    if (fold != 0u && p > 1) {
        if (lane == 0) {
            prev_m[0] = 0;
            int j = 0;
            for (int i = 1; i < p; ++i) {
                s8 ci = s_motif[i];
                while (j > 0 && ci != s_motif[j]) {
                    j = prev_m[j - 1];
                }
                if (ci == s_motif[j]) {
                    j += 1;
                }
                prev_m[i] = j;
            }
            int per = p - prev_m[p - 1];
            if (per > 0 && per < p && (p % per) == 0) {
                seed_cand_len = per;
            }
        }
        seed_cand_len = __shfl_sync(0xffffffffu, seed_cand_len, 0);
    }

    u32 sw_s = core_rel_start + ((best_off > (u32)p) ? (best_off - (u32)p) : 0u);
    u32 sw_e_rel = best_off + 2u * (u32)p;
    if (sw_e_rel > core_len) sw_e_rel = core_len;
    u32 sw_e = core_rel_start + sw_e_rel;

    int s_short_seed = 0;
    if (seed_cand_len == p && short_s == sw_s && short_e == sw_e && best_has_strict_raw) {
        s_short_seed = best_strict_raw;
    } else {
        int dummy_j = 0, dummy_st = 0;
        s_short_seed = warp_forward_2row_smem(
            lane,
            win + short_s,
            short_e - short_s,
            seed_cand_len,
            adaptive_band_width_dev(seed_cand_len),
            false,
            p_strict,
            prev_m,
            prev_i,
            prev_d,
            curr_m,
            curr_i,
            curr_d,
            s_motif,
            dummy_j,
            dummy_st
        );
    }

    u32 short_len = short_e - short_s;
    int self_strict_bonus = p_strict.match_score * p;
    bool fast_path_ok = false;
    if (seed_cand_len == p) {
        u32 short_tail = (short_len > (u32)p) ? (short_len - (u32)p) : 0u;
        u32 min_tail = ((u32)p / 2u > 1u) ? ((u32)p / 2u) : 1u;
        fast_path_ok = (short_tail >= min_tail)
            && ((double)(s_short_seed - self_strict_bonus)
                >= 0.85 * (double)p_strict.match_score * (double)short_tail);
    } else {
        double max_short = (double)p_strict.match_score * (double)short_len;
        fast_path_ok = (max_short > 0.0) && ((double)s_short_seed >= 0.85 * max_short);
    }

    if (lane == 0) {
        results[t] = {fast_path_ok ? 2u : 1u, best_off, s_short_seed, (u32)seed_cand_len};
    }
}

struct HitPosDist {
    u32 pos;
    int dist;
};

__device__ __forceinline__ void dswap(double& a, double& b) {
    if (a > b) {
        double tmp = a;
        a = b;
        b = tmp;
    }
}

__device__ __forceinline__ void sort_small_f64_dev(
    double& v0, double& v1, double& v2, double& v3, double& v4, double& v5, int n
) {
    if (n <= 1) return;
    if (n == 2) {
        dswap(v0, v1);
    } else if (n == 3) {
        dswap(v0, v1); dswap(v1, v2); dswap(v0, v1);
    } else if (n == 4) {
        dswap(v0, v1); dswap(v2, v3); dswap(v0, v2); dswap(v1, v3); dswap(v1, v2);
    } else if (n == 5) {
        dswap(v0, v1); dswap(v3, v4); dswap(v2, v4); dswap(v2, v3); dswap(v0, v3);
        dswap(v1, v4); dswap(v0, v2); dswap(v1, v3); dswap(v1, v2);
    } else {
        dswap(v1, v2); dswap(v0, v2); dswap(v0, v1); dswap(v4, v5); dswap(v3, v5); dswap(v3, v4);
        dswap(v0, v3); dswap(v1, v4); dswap(v2, v5); dswap(v2, v4); dswap(v1, v3); dswap(v2, v3);
    }
}

__device__ __forceinline__ double median_small_f64_dev(
    double v0, double v1, double v2, double v3, double v4, double v5, int n
) {
    if (n == 3) return v1;
    if (n == 4) return __dmul_rn(0.5, __dadd_rn(v1, v2));
    if (n == 5) return v2;
    if (n == 6) return __dmul_rn(0.5, __dadd_rn(v2, v3));
    if (n == 1) return v0;
    return __dmul_rn(0.5, __dadd_rn(v0, v1));
}

// Kernel 14: Stage 1 sliding-window harmonic smoothness evaluation (`seed.rs:828-880`).
// Supports `3 <= hw <= 6` and `min_inliers + 1 >= hw` (`gen_len = 2`), producing
// 0-ULP bit-exact results vs Rust CPU by using IEEE-754 `__d*_rn` intrinsics and
// host-precomputed `f64::ln()` LUT.
extern "C" __global__ void eval_harmonic_windows_kernel(
    const HitPosDist* __restrict__ hits,
    const double* __restrict__ ln_lut,
    u32 num_windows,
    u32 total_hits,
    u32 hw,
    u32 min_inliers,
    int max_period,
    int min_smoothness,
    u32 ln_stride,
    double alpha,
    u32* __restrict__ out_packed
) {
    __shared__ HitPosDist s_hits[256 + 8];
    u32 tid = threadIdx.x;
    u32 base = blockIdx.x * 256u;
    u32 load_end = (base < total_hits) ? min(256u + hw - 1u, total_hits - base) : 0u;
    if (tid < load_end) {
        s_hits[tid] = hits[base + tid];
    }
    if (tid + 256u < load_end) {
        s_hits[tid + 256u] = hits[base + tid + 256u];
    }
    __syncthreads();

    u32 gidx = base + tid;
    if (gidx >= num_windows) return;

    u32 raw_span = s_hits[tid + hw - 1u].pos - s_hits[tid].pos + 1u;
    if (raw_span > 150u) {
        out_packed[gidx] = 0u;
        return;
    }

    int k_hits = (int)hw;
    int d0 = s_hits[tid].dist;
    int d1 = s_hits[tid + 1u].dist;
    int d2 = s_hits[tid + 2u].dist;
    int d3 = (k_hits > 3) ? s_hits[tid + 3u].dist : d0;
    int d4 = (k_hits > 4) ? s_hits[tid + 4u].dist : d0;
    int d5 = (k_hits > 5) ? s_hits[tid + 5u].dist : d0;

    int d_min = min(min(d0, d1), d2);
    int d_max = max(max(d0, d1), d2);
    if (k_hits > 3) { d_min = min(d_min, d3); d_max = max(d_max, d3); }
    if (k_hits > 4) { d_min = min(d_min, d4); d_max = max(d_max, d4); }
    if (k_hits > 5) { d_min = min(d_min, d5); d_max = max(d_max, d5); }

    int smooth = 0;
    int period = 0;
    int inliers = 0;
    int inlier_lo = 0;
    int inlier_hi = 0;

    if (d_min > 0 && d_max <= max_period && (d_max - d_min) <= max(d_min / 20, 2)) {
        period = (d_min + d_max) / 2;
        smooth = (d_min == d_max) ? 100 : 90;
        inliers = k_hits;
        inlier_lo = 0;
        inlier_hi = k_hits - 1;
    } else {
        int best_inliers = 0;
        bool best_has_c1 = false;
        double best_p = 0.0;
        int best_smooth = 0;
        int best_lo = 0;
        int best_hi = 0;

        int req_base = max((int)min_inliers, 3);
        double max_p_f = (double)max_period;

        double df0 = (double)d0;
        double df1 = (double)d1;
        double df2 = (double)d2;
        double df3 = (double)d3;
        double df4 = (double)d4;
        double df5 = (double)d5;

        double sp0 = -1.0, sp1 = -1.0, sp2 = -1.0, sp3 = -1.0;

        for (int gi = 0; gi < 2; ++gi) {
            double dg = (gi == 0) ? df0 : df1;
            for (int c = 1; c <= 4; ++c) {
                double p_cand;
                if (c == 1) p_cand = dg;
                else if (c == 2) p_cand = __dmul_rn(dg, 0.5);
                else if (c == 3) p_cand = __ddiv_rn(dg, 3.0);
                else p_cand = __dmul_rn(dg, 0.25);

                if (p_cand < 1.0 || p_cand > max_p_f) continue;

                if (gi == 0) {
                    if (c == 1) sp0 = p_cand;
                    else if (c == 2) sp1 = p_cand;
                    else if (c == 3) sp2 = p_cand;
                    else sp3 = p_cand;
                } else {
                    if (p_cand == sp0 || p_cand == sp1 || p_cand == sp2 || p_cand == sp3) continue;
                }

                double tol = fmax(__dmul_rn(0.05, p_cand), 2.0);
                int min_needed = max(req_base, best_inliers);
                int cur_inliers = 0;
                double b0 = 0.0, b1 = 0.0, b2 = 0.0, b3 = 0.0, b4 = 0.0, b5 = 0.0;
                int c1_hits = 0;
                u32 m_mask = 0u;
                int cand_lo = -1;
                int cand_hi = 0;
                bool aborted = false;

                for (int wi = 0; wi < 6; ++wi) {
                    if (wi >= k_hits) break;
                    double x = (wi == 0) ? df0 : (wi == 1) ? df1 : (wi == 2) ? df2 : (wi == 3) ? df3 : (wi == 4) ? df4 : df5;
                    int xi_val = (wi == 0) ? d0 : (wi == 1) ? d1 : (wi == 2) ? d2 : (wi == 3) ? d3 : (wi == 4) ? d4 : d5;
                    double min_err = 1e308;
                    int best_m = 0;

                    for (int m = 1; m <= 4; ++m) {
                        double xf;
                        if (m == 1) xf = x;
                        else if (m == 2) xf = __dmul_rn(x, 0.5);
                        else if (m == 3) xf = __ddiv_rn(x, 3.0);
                        else xf = __dmul_rn(x, 0.25);

                        double err = fabs(__dsub_rn(xf, p_cand));
                        if (err <= tol) {
                            m_mask |= (1u << m);
                            if (err < min_err) {
                                min_err = err;
                                best_m = m;
                            }
                        }
                    }

                    if (best_m != 0) {
                        double lv;
                        if (xi_val >= 0 && (u32)xi_val < ln_stride) {
                            lv = __ldg(&ln_lut[(u32)(best_m - 1) * ln_stride + (u32)xi_val]);
                        } else {
                            double xf_fb = (best_m == 1) ? x : (best_m == 2) ? __dmul_rn(x, 0.5) : (best_m == 3) ? __ddiv_rn(x, 3.0) : __dmul_rn(x, 0.25);
                            lv = log(fmax(xf_fb, 1.0));
                        }
                        if (cur_inliers == 0) b0 = lv;
                        else if (cur_inliers == 1) b1 = lv;
                        else if (cur_inliers == 2) b2 = lv;
                        else if (cur_inliers == 3) b3 = lv;
                        else if (cur_inliers == 4) b4 = lv;
                        else b5 = lv;

                        cur_inliers += 1;
                        if (cand_lo < 0) cand_lo = wi;
                        cand_hi = wi;
                        if (best_m == 1) c1_hits += 1;
                    } else if (cur_inliers + (k_hits - 1 - wi) < min_needed) {
                        aborted = true;
                        break;
                    }
                }

                if (aborted || cur_inliers < min_needed) continue;
                bool has_c1 = (c1_hits >= 1);
                if (!has_c1 && __popc(m_mask & 0x1Cu) < 2) continue;
                if (cur_inliers < best_inliers || (cur_inliers == best_inliers && !has_c1 && best_has_c1)) continue;

                sort_small_f64_dev(b0, b1, b2, b3, b4, b5, cur_inliers);
                double med = median_small_f64_dev(b0, b1, b2, b3, b4, b5, cur_inliers);

                b0 = fabs(__dsub_rn(b0, med));
                if (cur_inliers > 1) b1 = fabs(__dsub_rn(b1, med));
                if (cur_inliers > 2) b2 = fabs(__dsub_rn(b2, med));
                if (cur_inliers > 3) b3 = fabs(__dsub_rn(b3, med));
                if (cur_inliers > 4) b4 = fabs(__dsub_rn(b4, med));
                if (cur_inliers > 5) b5 = fabs(__dsub_rn(b5, med));

                sort_small_f64_dev(b0, b1, b2, b3, b4, b5, cur_inliers);
                double mad = median_small_f64_dev(b0, b1, b2, b3, b4, b5, cur_inliers);

                double robust_cv = (med > 1e-9) ? __ddiv_rn(__dmul_rn(mad, 1.4826), med) : 0.0;
                int sm = (int)round(__dmul_rn(__ddiv_rn(alpha, __dadd_rn(robust_cv, alpha)), 100.0));

                bool better = (cur_inliers > best_inliers)
                    || (cur_inliers == best_inliers && (int)has_c1 > (int)best_has_c1)
                    || (cur_inliers == best_inliers && has_c1 == best_has_c1 && sm > best_smooth)
                    || (cur_inliers == best_inliers && has_c1 == best_has_c1 && sm == best_smooth && p_cand > best_p);
                if (better) {
                    best_inliers = cur_inliers;
                    best_has_c1 = has_c1;
                    best_smooth = sm;
                    best_p = p_cand;
                    best_lo = cand_lo;
                    best_hi = cand_hi;
                }
            }
        }
        smooth = best_smooth;
        period = (int)round(best_p);
        inliers = best_inliers;
        inlier_lo = best_lo;
        inlier_hi = best_hi;
    }

    if (period <= 0 || smooth <= min_smoothness) {
        out_packed[gidx] = 0u;
        return;
    }

    u32 first_pos = s_hits[tid + (u32)inlier_lo].pos;
    u32 last_pos = s_hits[tid + (u32)inlier_hi].pos;
    u32 span = last_pos - first_pos + 1u;
    u32 max_allowed_span = (period <= 6)
        ? max(2u * (u32)period, hw + 2u)
        : (period <= 25)
            ? max((u32)period / 2u, hw + 2u)
            : min(max((u32)period / 2u, 16u), 150u);
    if (span > max_allowed_span) {
        out_packed[gidx] = 0u;
        return;
    }

    u32 sm_u = (u32)(smooth < 0 ? 0 : (smooth > 100 ? 100 : smooth));
    out_packed[gidx] = (1u << 31)
        | ((sm_u & 0x7Fu) << 24)
        | (((u32)inliers & 0xFu) << 20)
        | (((u32)inlier_lo & 7u) << 17)
        | (((u32)inlier_hi & 7u) << 14)
        | ((u32)period & 0x3FFFu);
}
