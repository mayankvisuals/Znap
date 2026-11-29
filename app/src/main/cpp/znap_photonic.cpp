#include <android/bitmap.h>
#include <android/log.h>
#include <jni.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#define LOG_TAG "ZnapPhotonic"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, LOG_TAG, __VA_ARGS__)
#define LOGW(...) __android_log_print(ANDROID_LOG_WARN, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

constexpr uint32_t YUV_MAGIC = 0x56594E5Au; // "ZNYV"
constexpr int MAX_THREADS = 8;

inline int clampInt(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float clampFloat(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline uint8_t clampByte(int v) {
    return static_cast<uint8_t>(v < 0 ? 0 : (v > 255 ? 255 : v));
}

template <typename Fn>
void parallelForRows(int totalRows, Fn&& fn) {
    const int hw = static_cast<int>(std::thread::hardware_concurrency());
    const int numThreads = clampInt(hw > 0 ? hw : 4, 1, std::min(MAX_THREADS, std::max(1, totalRows / 32)));
    if (numThreads <= 1 || totalRows < 64) {
        fn(0, totalRows);
        return;
    }
    std::vector<std::thread> workers;
    workers.reserve(numThreads - 1);
    const int chunk = (totalRows + numThreads - 1) / numThreads;
    for (int t = 1; t < numThreads; ++t) {
        const int y0 = t * chunk;
        const int y1 = std::min(totalRows, y0 + chunk);
        if (y0 < y1) {
            workers.emplace_back([&, y0, y1]() { fn(y0, y1); });
        }
    }
    fn(0, std::min(totalRows, chunk));
    for (auto& w : workers) {
        w.join();
    }
}

struct YuvFrame {
    int width = 0;
    int height = 0;
    int uvWidth = 0;
    int uvHeight = 0;
    std::vector<uint8_t> y;
    std::vector<uint8_t> u;
    std::vector<uint8_t> v;
};

bool loadYuvFrameBinary(const char* path, YuvFrame& out) {
    if (!path) return false;
    FILE* f = std::fopen(path, "rb");
    if (!f) {
        LOGE("Failed to open YUV binary: %s", path);
        return false;
    }

    uint32_t header[3] = {0, 0, 0};
    if (std::fread(header, sizeof(uint32_t), 3, f) != 3) {
        std::fclose(f);
        return false;
    }
    if (header[0] != YUV_MAGIC || header[1] < 16 || header[2] < 16 ||
        header[1] > 12000 || header[2] > 12000) {
        std::fclose(f);
        LOGE("Invalid YUV binary header in %s", path);
        return false;
    }

    out.width = static_cast<int>(header[1]);
    out.height = static_cast<int>(header[2]);
    out.uvWidth = (out.width + 1) / 2;
    out.uvHeight = (out.height + 1) / 2;

    const size_t ySize = static_cast<size_t>(out.width) * static_cast<size_t>(out.height);
    const size_t uvSize = static_cast<size_t>(out.uvWidth) * static_cast<size_t>(out.uvHeight);

    out.y.resize(ySize);
    out.u.resize(uvSize);
    out.v.resize(uvSize);

    const bool ok =
        std::fread(out.y.data(), 1, ySize, f) == ySize &&
        std::fread(out.u.data(), 1, uvSize, f) == uvSize &&
        std::fread(out.v.data(), 1, uvSize, f) == uvSize;
    std::fclose(f);
    if (!ok) {
        LOGE("Truncated YUV binary in %s", path);
    }
    return ok;
}

double computeCenterSharpness(const YuvFrame& frame) {
    const int x0 = frame.width / 4;
    const int x1 = (frame.width * 3) / 4;
    const int y0 = frame.height / 4;
    const int y1 = (frame.height * 3) / 4;
    double energy = 0.0;
    int count = 0;
    for (int y = std::max(2, y0); y < std::min(frame.height - 2, y1); y += 2) {
        const uint8_t* row = frame.y.data() + y * frame.width;
        const uint8_t* up = row - frame.width;
        const uint8_t* dn = row + frame.width;
        for (int x = std::max(2, x0); x < std::min(frame.width - 2, x1); x += 2) {
            const int lap = std::abs(4 * static_cast<int>(row[x]) -
                                     static_cast<int>(row[x - 1]) -
                                     static_cast<int>(row[x + 1]) -
                                     static_cast<int>(up[x]) -
                                     static_cast<int>(dn[x]));
            energy += lap;
            count++;
        }
    }
    return count > 0 ? energy / count : 0.0;
}

std::vector<uint8_t> buildAlignThumb(const uint8_t* luma, int w, int h, int tw, int th) {
    std::vector<uint8_t> out(static_cast<size_t>(tw) * th);
    for (int ty = 0; ty < th; ++ty) {
        const int sy = (ty * h) / th;
        const uint8_t* srcRow = luma + sy * w;
        uint8_t* dstRow = out.data() + ty * tw;
        for (int tx = 0; tx < tw; ++tx) {
            dstRow[tx] = srcRow[(tx * w) / tw];
        }
    }
    return out;
}

void findGlobalShiftThumbAround(
    const std::vector<uint8_t>& candThumb,
    const std::vector<uint8_t>& refThumb,
    int tw,
    int th,
    int centerDx,
    int centerDy,
    int searchRadius,
    float& outEvScale,
    int& outDx,
    int& outDy
) {
    double sumCand = 0.0, sumRef = 0.0;
    const int marginX = std::abs(centerDx) + searchRadius + 2;
    const int marginY = std::abs(centerDy) + searchRadius + 2;
    for (int y = std::max(2, marginY); y < th - std::max(2, marginY); y += 2) {
        for (int x = std::max(2, marginX); x < tw - std::max(2, marginX); x += 2) {
            sumCand += candThumb[y * tw + x];
            sumRef += refThumb[y * tw + x];
        }
    }
    const float evScale = sumCand > 1.0 ? clampFloat(static_cast<float>(sumRef / sumCand), 0.5f, 4.0f) : 1.0f;
    outEvScale = evScale;

    int bestDx = centerDx, bestDy = centerDy;
    long long bestSad = (1LL << 60);

    for (int dy = centerDy - searchRadius; dy <= centerDy + searchRadius; ++dy) {
        for (int dx = centerDx - searchRadius; dx <= centerDx + searchRadius; ++dx) {
            long long sad = 0;
            for (int y = std::max(2, marginY); y < th - std::max(2, marginY); y += 2) {
                const int cy = clampInt(y + dy, 0, th - 1);
                const int rRow = y * tw;
                const int cRow = cy * tw;
                for (int x = std::max(2, marginX); x < tw - std::max(2, marginX); x += 2) {
                    const int cx = clampInt(x + dx, 0, tw - 1);
                    const int cVal = std::min(255, static_cast<int>(candThumb[cRow + cx] * evScale));
                    sad += std::abs(static_cast<int>(refThumb[rRow + x]) - cVal);
                }
            }
            if (sad < bestSad) {
                bestSad = sad;
                bestDx = dx;
                bestDy = dy;
            }
        }
    }
    outDx = bestDx;
    outDy = bestDy;
}

void findCoarseToFineGlobalShift(
    const uint8_t* candY,
    const uint8_t* refY,
    int w,
    int h,
    float& outEvScale,
    int& outGlobalDx,
    int& outGlobalDy
) {
    const int tw1 = 192;
    const int th1 = std::max(32, (tw1 * h) / w);
    const auto refThumb1 = buildAlignThumb(refY, w, h, tw1, th1);
    const auto candThumb1 = buildAlignThumb(candY, w, h, tw1, th1);

    int tDx1 = 0, tDy1 = 0;
    float evDummy = 1.0f;
    findGlobalShiftThumbAround(candThumb1, refThumb1, tw1, th1, 0, 0, 10, evDummy, tDx1, tDy1);

    const int tw2 = std::min(w, 480);
    const int th2 = std::max(64, (tw2 * h) / w);
    const auto refThumb2 = buildAlignThumb(refY, w, h, tw2, th2);
    const auto candThumb2 = buildAlignThumb(candY, w, h, tw2, th2);

    const int centerDx2 = (tDx1 * tw2) / tw1;
    const int centerDy2 = (tDy1 * tw2) / tw1;
    int tDx2 = centerDx2, tDy2 = centerDy2;
    findGlobalShiftThumbAround(candThumb2, refThumb2, tw2, th2, centerDx2, centerDy2, 4, outEvScale, tDx2, tDy2);

    outGlobalDx = (tDx2 * w) / tw2;
    outGlobalDy = (tDy2 * h) / tw2;
}

inline void catmullWeights(float t, float wOut[4]) {
    const float t2 = t * t;
    const float t3 = t2 * t;
    wOut[0] = -0.5f * t + t2 - 0.5f * t3;
    wOut[1] = 1.0f - 2.5f * t2 + 1.5f * t3;
    wOut[2] = 0.5f * t + 2.0f * t2 - 1.5f * t3;
    wOut[3] = -0.5f * t2 + 0.5f * t3;
}

// Align candidate frame to reference using 2-stage coarse-to-fine pyramid + 16x16 sub-pixel grid,
// Catmull-Rom 4x4 bicubic warp on Y (zero bilinear blur), and motion-rejected U/V chroma averaging.
void alignFrameToRef(
    const YuvFrame& ref,
    const YuvFrame& cand,
    std::vector<uint8_t>& outAlignedY,
    std::vector<float>& accU,
    std::vector<float>& accV,
    std::vector<float>& accWuv
) {
    const int w = ref.width;
    const int h = ref.height;
    float evScale = 1.0f;
    int globalDx = 0, globalDy = 0;
    findCoarseToFineGlobalShift(cand.y.data(), ref.y.data(), w, h, evScale, globalDx, globalDy);

    constexpr int GRID = 16;
    const int blockW = std::max(32, w / GRID);
    const int blockH = std::max(32, h / GRID);
    std::vector<float> gridFx(GRID * GRID, static_cast<float>(globalDx));
    std::vector<float> gridFy(GRID * GRID, static_cast<float>(globalDy));
    std::vector<int> gridDx(GRID * GRID, globalDx);
    std::vector<int> gridDy(GRID * GRID, globalDy);

    parallelForRows(GRID, [&](int gy0, int gy1) {
        for (int gy = gy0; gy < gy1; ++gy) {
            const int by0 = std::max(8, gy * blockH + blockH / 4);
            const int by1 = std::min(h - 8, gy * blockH + (blockH * 3) / 4);
            for (int gx = 0; gx < GRID; ++gx) {
                const int bx0 = std::max(8, gx * blockW + blockW / 4);
                const int bx1 = std::min(w - 8, gx * blockW + (blockW * 3) / 4);
                int bestDx = globalDx;
                int bestDy = globalDy;
                long long bestSad = (1LL << 60);

                for (int dyOff = -8; dyOff <= 8; dyOff += 2) {
                    const int dy = globalDy + dyOff;
                    for (int dxOff = -8; dxOff <= 8; dxOff += 2) {
                        const int dx = globalDx + dxOff;
                        long long sad = 0;
                        for (int y = by0; y < by1; y += 4) {
                            const int cy = clampInt(y + dy, 0, h - 1);
                            const uint8_t* rRow = ref.y.data() + y * w;
                            const uint8_t* cRow = cand.y.data() + cy * w;
                            for (int x = bx0; x < bx1; x += 4) {
                                const int cx = clampInt(x + dx, 0, w - 1);
                                sad += std::abs(static_cast<int>(rRow[x]) - static_cast<int>(cRow[cx]));
                            }
                        }
                        if (sad < bestSad) {
                            bestSad = sad;
                            bestDx = dx;
                            bestDy = dy;
                        }
                    }
                }
                long long sad3[3][3];
                int fineDx = bestDx, fineDy = bestDy;
                bestSad = (1LL << 60);
                for (int oy = -1; oy <= 1; ++oy) {
                    const int dy = bestDy + oy;
                    for (int ox = -1; ox <= 1; ++ox) {
                        const int dx = bestDx + ox;
                        long long sad = 0;
                        for (int y = by0; y < by1; y += 4) {
                            const int cy = clampInt(y + dy, 0, h - 1);
                            const uint8_t* rRow = ref.y.data() + y * w;
                            const uint8_t* cRow = cand.y.data() + cy * w;
                            for (int x = bx0; x < bx1; x += 4) {
                                const int cx = clampInt(x + dx, 0, w - 1);
                                sad += std::abs(static_cast<int>(rRow[x]) - static_cast<int>(cRow[cx]));
                            }
                        }
                        sad3[oy + 1][ox + 1] = sad;
                        if (sad < bestSad) {
                            bestSad = sad;
                            fineDx = dx;
                            fineDy = dy;
                        }
                    }
                }
                float subX = 0.0f, subY = 0.0f;
                if (fineDx == bestDx && fineDy == bestDy) {
                    const double denomX = static_cast<double>(sad3[1][0] - 2LL * sad3[1][1] + sad3[1][2]);
                    const double denomY = static_cast<double>(sad3[0][1] - 2LL * sad3[1][1] + sad3[2][1]);
                    if (denomX > 4.0) {
                        subX = clampFloat(static_cast<float>(0.5 * (sad3[1][0] - sad3[1][2]) / denomX), -0.48f, 0.48f);
                    }
                    if (denomY > 4.0) {
                        subY = clampFloat(static_cast<float>(0.5 * (sad3[0][1] - sad3[2][1]) / denomY), -0.48f, 0.48f);
                    }
                }
                gridDx[gy * GRID + gx] = fineDx;
                gridDy[gy * GRID + gx] = fineDy;
                gridFx[gy * GRID + gx] = static_cast<float>(fineDx) + subX;
                gridFy[gy * GRID + gx] = static_cast<float>(fineDy) + subY;
            }
        }
    });

    outAlignedY.resize(static_cast<size_t>(w) * h);
    parallelForRows(h, [&](int y0, int y1) {
        const float gridScaleX = static_cast<float>(GRID - 1) / std::max(1, w - 1);
        const float gridScaleY = static_cast<float>(GRID - 1) / std::max(1, h - 1);
        float wx[4], wy[4];
        for (int y = y0; y < y1; ++y) {
            const float gfy = y * gridScaleY;
            const int gy0 = clampInt(static_cast<int>(gfy), 0, GRID - 1);
            const int gy1 = std::min(GRID - 1, gy0 + 1);
            const float bwy = gfy - gy0;
            const int gRow0 = gy0 * GRID;
            const int gRow1 = gy1 * GRID;
            uint8_t* dstRow = outAlignedY.data() + static_cast<size_t>(y) * w;

            for (int x = 0; x < w; ++x) {
                const float gfx = x * gridScaleX;
                const int gx0 = clampInt(static_cast<int>(gfx), 0, GRID - 1);
                const int gx1 = std::min(GRID - 1, gx0 + 1);
                const float bwx = gfx - gx0;

                const float sxTop = gridFx[gRow0 + gx0] + (gridFx[gRow0 + gx1] - gridFx[gRow0 + gx0]) * bwx;
                const float sxBot = gridFx[gRow1 + gx0] + (gridFx[gRow1 + gx1] - gridFx[gRow1 + gx0]) * bwx;
                const float shiftX = sxTop + (sxBot - sxTop) * bwy;

                const float syTop = gridFy[gRow0 + gx0] + (gridFy[gRow0 + gx1] - gridFy[gRow0 + gx0]) * bwx;
                const float syBot = gridFy[gRow1 + gx0] + (gridFy[gRow1 + gx1] - gridFy[gRow1 + gx0]) * bwx;
                const float shiftY = syTop + (syBot - syTop) * bwy;

                const float sampleX = clampFloat(static_cast<float>(x) + shiftX, 0.0f, static_cast<float>(w - 1));
                const float sampleY = clampFloat(static_cast<float>(y) + shiftY, 0.0f, static_cast<float>(h - 1));
                const int ix = clampInt(static_cast<int>(sampleX), 0, w - 1);
                const int iy = clampInt(static_cast<int>(sampleY), 0, h - 1);
                const float fx = sampleX - ix;
                const float fy = sampleY - iy;

                // Fast path on exact integer pixel; otherwise 4x4 Catmull-Rom Bicubic keeps crisp edges
                if (fx < 0.02f && fy < 0.02f) {
                    dstRow[x] = cand.y[iy * w + ix];
                } else {
                    catmullWeights(fx, wx);
                    catmullWeights(fy, wy);
                    const int ixM1 = std::max(0, ix - 1);
                    const int ixP1 = std::min(w - 1, ix + 1);
                    const int ixP2 = std::min(w - 1, ix + 2);
                    float val = 0.0f;
                    for (int r = 0; r < 4; ++r) {
                        const int ry = clampInt(iy + r - 1, 0, h - 1);
                        const uint8_t* srcR = cand.y.data() + ry * w;
                        const float rowInterp =
                            wx[0] * srcR[ixM1] +
                            wx[1] * srcR[ix] +
                            wx[2] * srcR[ixP1] +
                            wx[3] * srcR[ixP2];
                        val += wy[r] * rowInterp;
                    }
                    dstRow[x] = clampByte(static_cast<int>(val + 0.5f));
                }
            }
        }
    });

    // Motion-rejected temporal average on U & V
    const int uvW = ref.uvWidth;
    const int uvH = ref.uvHeight;
    parallelForRows(uvH, [&](int y0, int y1) {
        for (int uy = y0; uy < y1; ++uy) {
            const int gy = clampInt((uy * GRID) / uvH, 0, GRID - 1);
            const int rowOff = uy * uvW;
            for (int ux = 0; ux < uvW; ++ux) {
                const int gx = clampInt((ux * GRID) / uvW, 0, GRID - 1);
                const int dxUv = gridDx[gy * GRID + gx] / 2;
                const int dyUv = gridDy[gy * GRID + gx] / 2;
                const int cx = clampInt(ux + dxUv, 0, uvW - 1);
                const int cy = clampInt(uy + dyUv, 0, uvH - 1);
                const int cIdx = cy * uvW + cx;
                const int rIdx = rowOff + ux;

                const float du = std::abs(static_cast<float>(cand.u[cIdx]) - static_cast<float>(ref.u[rIdx]));
                const float dv = std::abs(static_cast<float>(cand.v[cIdx]) - static_cast<float>(ref.v[rIdx]));
                const float dMax = std::max(du, dv);
                const float weight = (dMax <= 7.0f) ? 1.0f : clampFloat(1.0f - (dMax - 7.0f) / 16.0f, 0.0f, 1.0f);

                accU[rIdx] += static_cast<float>(cand.u[cIdx]) * weight;
                accV[rIdx] += static_cast<float>(cand.v[cIdx]) * weight;
                accWuv[rIdx] += weight;
            }
        }
    });
}

// Estimate real baseline sensor noise variance from the flattest 20% of blocks in reference luma
float estimateReferenceNoiseVar(const std::vector<uint8_t>& refY, int w, int h) {
    const int stepY = std::max(16, h / 32);
    const int stepX = std::max(16, w / 32);
    std::vector<float> blockVars;
    blockVars.reserve(1024);

    for (int y = 8; y < h - 8; y += stepY) {
        for (int x = 8; x < w - 8; x += stepX) {
            double hfSum = 0.0;
            int cnt = 0;
            for (int dy = -2; dy <= 2; ++dy) {
                const uint8_t* row = refY.data() + (y + dy) * w;
                const uint8_t* up = row - w;
                const uint8_t* dn = row + w;
                for (int dx = -2; dx <= 2; ++dx) {
                    const int xx = x + dx;
                    const int lap = std::abs(4 * static_cast<int>(row[xx]) -
                                             static_cast<int>(row[xx - 1]) -
                                             static_cast<int>(row[xx + 1]) -
                                             static_cast<int>(up[xx]) -
                                             static_cast<int>(dn[xx]));
                    hfSum += lap;
                    cnt++;
                }
            }
            if (cnt > 0) {
                const float mad = static_cast<float>(hfSum / cnt);
                const float estSigma = mad * 0.42f;
                blockVars.push_back(estSigma * estSigma);
            }
        }
    }
    if (blockVars.empty()) return 14.0f;
    const size_t qIdx = blockVars.size() / 5;
    std::nth_element(blockVars.begin(), blockVars.begin() + qIdx, blockVars.end());
    return clampFloat(blockVars[qIdx], 5.5f, 34.0f);
}

// Per-tile 16x16 lucky sharpness picking + 4-shift 8x8 2D DCT Scene-Adaptive Wiener Merge
void mergeBurstDctWiener(
    const std::vector<std::vector<uint8_t>>& alignedFramesY,
    int globalRefIdx,
    int w,
    int h,
    std::vector<uint8_t>& outFinalY
) {
    const int numFrames = static_cast<int>(alignedFramesY.size());
    const float estNoiseVar = estimateReferenceNoiseVar(alignedFramesY[globalRefIdx], w, h);

    constexpr int LUCKY_GRID = 16;
    const int tileW = std::max(16, w / LUCKY_GRID);
    const int tileH = std::max(16, h / LUCKY_GRID);
    std::vector<int> luckyRef(LUCKY_GRID * LUCKY_GRID, globalRefIdx);

    // Score each aligned frame per tile; reject tiles whose structure shifted due to moving objects
    for (int gy = 0; gy < LUCKY_GRID; ++gy) {
        const int y0 = std::max(2, gy * tileH + 2);
        const int y1 = std::min(h - 2, (gy + 1) * tileH - 2);
        for (int gx = 0; gx < LUCKY_GRID; ++gx) {
            const int x0 = std::max(2, gx * tileW + 2);
            const int x1 = std::min(w - 2, (gx + 1) * tileW - 2);

            int bestK = globalRefIdx;
            double bestSharp = -1.0;
            const uint8_t* gPtr = alignedFramesY[globalRefIdx].data();

            for (int k = 0; k < numFrames; ++k) {
                const uint8_t* fPtr = alignedFramesY[k].data();
                double sharp = 0.0;
                double mad = 0.0;
                int cnt = 0;
                for (int y = y0; y < y1; y += 3) {
                    const uint8_t* row = fPtr + y * w;
                    const uint8_t* up = row - w;
                    const uint8_t* dn = row + w;
                    const uint8_t* gRow = gPtr + y * w;
                    for (int x = x0; x < x1; x += 3) {
                        const int lap = std::abs(4 * static_cast<int>(row[x]) -
                                                 static_cast<int>(row[x - 1]) -
                                                 static_cast<int>(row[x + 1]) -
                                                 static_cast<int>(up[x]) -
                                                 static_cast<int>(dn[x]));
                        sharp += lap;
                        mad += std::abs(static_cast<int>(row[x]) - static_cast<int>(gRow[x]));
                        cnt++;
                    }
                }
                if (cnt > 0 && (mad / cnt) < 11.0 && (sharp / cnt) > bestSharp) {
                    bestSharp = sharp / cnt;
                    bestK = k;
                }
            }
            luckyRef[gy * LUCKY_GRID + gx] = bestK;
        }
    }

    // Orthonormal 8x8 DCT-II basis
    float C[8][8];
    constexpr float kPi = 3.14159265358979f;
    for (int u = 0; u < 8; ++u) {
        const float alpha = (u == 0) ? 0.35355339f : 0.5f;
        for (int x = 0; x < 8; ++x) {
            C[u][x] = alpha * std::cos(((2.0f * x + 1.0f) * u * kPi) / 16.0f);
        }
    }

    const size_t totalPx = static_cast<size_t>(w) * h;
    std::vector<float> accFinal(totalPx, 0.0f);
    std::vector<uint8_t> accCount(totalPx, 0);

    auto runShiftedPass = [&](int offX, int offY) {
        const int blocksY = (h - offY) / 8;
        const int blocksX = (w - offX) / 8;
        if (blocksY <= 0 || blocksX <= 0) return;

        parallelForRows(blocksY, [&](int by0, int by1) {
            std::vector<float> coeffs(static_cast<size_t>(numFrames) * 64);
            float tmp[64];
            float merged[64];

            for (int by = by0; by < by1; ++by) {
                const int py = offY + by * 8;
                const int gy = clampInt((py * LUCKY_GRID) / h, 0, LUCKY_GRID - 1);
                for (int bx = 0; bx < blocksX; ++bx) {
                    const int px = offX + bx * 8;
                    const int gx = clampInt((px * LUCKY_GRID) / w, 0, LUCKY_GRID - 1);
                    const int rIdx = luckyRef[gy * LUCKY_GRID + gx];

                    // Forward 2D DCT-II for all aligned frames on this 8x8 block
                    for (int k = 0; k < numFrames; ++k) {
                        const uint8_t* fBase = alignedFramesY[k].data() + py * w + px;
                        for (int r = 0; r < 8; ++r) {
                            const uint8_t* sRow = fBase + r * w;
                            for (int u = 0; u < 8; ++u) {
                                tmp[r * 8 + u] =
                                    C[u][0] * sRow[0] + C[u][1] * sRow[1] + C[u][2] * sRow[2] + C[u][3] * sRow[3] +
                                    C[u][4] * sRow[4] + C[u][5] * sRow[5] + C[u][6] * sRow[6] + C[u][7] * sRow[7];
                            }
                        }
                        float* dstC = coeffs.data() + k * 64;
                        for (int c = 0; c < 8; ++c) {
                            for (int v = 0; v < 8; ++v) {
                                dstC[v * 8 + c] =
                                    C[v][0] * tmp[0 * 8 + c] + C[v][1] * tmp[1 * 8 + c] +
                                    C[v][2] * tmp[2 * 8 + c] + C[v][3] * tmp[3 * 8 + c] +
                                    C[v][4] * tmp[4 * 8 + c] + C[v][5] * tmp[5 * 8 + c] +
                                    C[v][6] * tmp[6 * 8 + c] + C[v][7] * tmp[7 * 8 + c];
                            }
                        }
                    }

                    const float* refC = coeffs.data() + rIdx * 64;
                    const float refDc = refC[0];
                    const float meanLuma = clampFloat(refDc * 0.125f, 0.0f, 255.0f);
                    // Photon noise relative to sRGB gamma-encoded luma is stronger in dark shadows
                    const float shadowNoiseMult = 1.28f - 0.36f * (meanLuma / 255.0f);
                    const float blockNoiseVar = std::max(7.5f, estNoiseVar) * shadowNoiseMult;

                    float frameGainScale[16];
                    bool frameMotionReject[16];
                    const int safeFrames = std::min(numFrames, 16);
                    for (int k = 0; k < safeFrames; ++k) {
                        const float cDc = coeffs[k * 64];
                        const float dcDiff = std::abs(cDc - refDc) * 0.125f;
                        frameMotionReject[k] = (dcDiff > 16.0f);
                        frameGainScale[k] = (refDc > 32.0f && cDc > 16.0f)
                            ? clampFloat(refDc / cDc, 0.90f, 1.11f)
                            : 1.0f;
                    }

                    // Scene-adaptive Hasinoff frequency Wiener shrinkage with motion rejection
                    for (int v = 0; v < 8; ++v) {
                        for (int u = 0; u < 8; ++u) {
                            const int b = v * 8 + u;
                            const float rVal = refC[b];
                            const float freqVar = blockNoiseVar * (1.0f + 0.14f * static_cast<float>(u + v));
                            float sum = rVal;
                            for (int k = 0; k < safeFrames; ++k) {
                                if (k == rIdx) continue;
                                if (frameMotionReject[k]) {
                                    sum += rVal;
                                    continue;
                                }
                                const float cVal = (b == 0) ? coeffs[k * 64] : (coeffs[k * 64 + b] * frameGainScale[k]);
                                const float d = cVal - rVal;
                                const float d2 = d * d;
                                const float alpha = d2 / (d2 + 2.25f * freqVar);
                                sum += cVal + alpha * (rVal - cVal);
                            }
                            merged[b] = sum / static_cast<float>(safeFrames);
                        }
                    }

                    // Inverse 2D DCT-II (using transpose C^T)
                    for (int r = 0; r < 8; ++r) {
                        const float* mRow = merged + r * 8;
                        for (int x = 0; x < 8; ++x) {
                            tmp[r * 8 + x] =
                                C[0][x] * mRow[0] + C[1][x] * mRow[1] + C[2][x] * mRow[2] + C[3][x] * mRow[3] +
                                C[4][x] * mRow[4] + C[5][x] * mRow[5] + C[6][x] * mRow[6] + C[7][x] * mRow[7];
                        }
                    }
                    float* dstOut = accFinal.data() + py * w + px;
                    uint8_t* dstCnt = accCount.data() + py * w + px;
                    for (int y = 0; y < 8; ++y) {
                        float* oRow = dstOut + y * w;
                        uint8_t* cRow = dstCnt + y * w;
                        for (int x = 0; x < 8; ++x) {
                            oRow[x] +=
                                C[0][y] * tmp[0 * 8 + x] + C[1][y] * tmp[1 * 8 + x] +
                                C[2][y] * tmp[2 * 8 + x] + C[3][y] * tmp[3 * 8 + x] +
                                C[4][y] * tmp[4 * 8 + x] + C[5][y] * tmp[5 * 8 + x] +
                                C[6][y] * tmp[6 * 8 + x] + C[7][y] * tmp[7 * 8 + x];
                            cRow[x] += 1;
                        }
                    }
                }
            }
        });
    };

    // Full 4-phase overlapping 8x8 passes remove both horizontal & vertical block boundary bias
    runShiftedPass(0, 0);
    runShiftedPass(4, 0);
    runShiftedPass(0, 4);
    runShiftedPass(4, 4);

    outFinalY.resize(totalPx);
    const uint8_t* fallbackPtr = alignedFramesY[globalRefIdx].data();
    parallelForRows(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const size_t row = static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                const uint8_t cnt = accCount[row + x];
                outFinalY[row + x] = cnt > 0
                    ? clampByte(static_cast<int>(accFinal[row + x] / cnt + 0.5f))
                    : fallbackPtr[row + x];
            }
        }
    });
}

// Gentle de-ringed optical MTF recovery on raw YUV burst output (restores fine lens crispness
// lost when vendor EDGE_MODE_OFF disables artificial sharpening)
void applyOpticalMtfLiftY(std::vector<uint8_t>& yPlane, int w, int h) {
    if (w < 8 || h < 8) return;
    std::vector<uint8_t> src = yPlane;
    parallelForRows(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const int yu = std::max(0, y - 1);
            const int yd = std::min(h - 1, y + 1);
            const uint8_t* rUp = src.data() + static_cast<size_t>(yu) * w;
            const uint8_t* rCur = src.data() + static_cast<size_t>(y) * w;
            const uint8_t* rDn = src.data() + static_cast<size_t>(yd) * w;
            uint8_t* dst = yPlane.data() + static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                const int xl = std::max(0, x - 1);
                const int xr = std::min(w - 1, x + 1);
                const int c = rCur[x];
                if (c <= 36) continue;

                const int u = rUp[x], d = rDn[x], l = rCur[xl], r = rCur[xr];
                const int minN = std::min({c, u, d, l, r});
                const int maxN = std::max({c, u, d, l, r});
                const int spread = maxN - minN;
                if (spread <= 9) continue;

                const int blur = (
                    4 * c +
                    2 * (u + d + l + r) +
                    rUp[xl] + rUp[xr] + rDn[xl] + rDn[xr]
                ) >> 4;
                const float gate = clampFloat((spread - 9.0f) / 14.0f, 0.0f, 1.0f);
                const int lifted = static_cast<int>(c + (c - blur) * (0.28f * gate) + 0.5f);
                dst[x] = clampByte(clampInt(lifted, std::max(0, minN - 3), std::min(255, maxN + 3)));
            }
        }
    });
}

// 2-level Gaussian-blurred + local-grid-aligned Laplacian pyramid fusion between merged YUV and -1.6 EV dark frame
void fuseLaplacianHighlightYuv(
    std::vector<uint8_t>& baseY,
    std::vector<uint8_t>& baseU,
    std::vector<uint8_t>& baseV,
    const YuvFrame& dark,
    int w,
    int h,
    int uvW,
    int uvH
) {
    float evScale = 1.0f;
    int globalDx = 0, globalDy = 0;
    findCoarseToFineGlobalShift(dark.y.data(), baseY.data(), w, h, evScale, globalDx, globalDy);

    // Verify dark frame is actually underexposed (if AE hadn't settled, avoid muddying bright regions)
    if (evScale < 1.08f) {
        return;
    }

    // Local 16x16 grid refinement on dark frame (brightness-compensated SAD) so clouds/leaves/buildings don't ghost
    constexpr int GRID = 16;
    const int blockW = std::max(32, w / GRID);
    const int blockH = std::max(32, h / GRID);
    std::vector<int> gridDx(GRID * GRID, globalDx);
    std::vector<int> gridDy(GRID * GRID, globalDy);

    parallelForRows(GRID, [&](int gy0, int gy1) {
        for (int gy = gy0; gy < gy1; ++gy) {
            const int by0 = std::max(8, gy * blockH + blockH / 4);
            const int by1 = std::min(h - 8, gy * blockH + (blockH * 3) / 4);
            for (int gx = 0; gx < GRID; ++gx) {
                const int bx0 = std::max(8, gx * blockW + blockW / 4);
                const int bx1 = std::min(w - 8, gx * blockW + (blockW * 3) / 4);
                int bestDx = globalDx, bestDy = globalDy;
                long long bestSad = (1LL << 60);
                for (int dyOff = -6; dyOff <= 6; dyOff += 2) {
                    const int dy = globalDy + dyOff;
                    for (int dxOff = -6; dxOff <= 6; dxOff += 2) {
                        const int dx = globalDx + dxOff;
                        long long sad = 0;
                        for (int y = by0; y < by1; y += 4) {
                            const int cy = clampInt(y + dy, 0, h - 1);
                            const uint8_t* bRow = baseY.data() + y * w;
                            const uint8_t* dRow = dark.y.data() + cy * w;
                            for (int x = bx0; x < bx1; x += 4) {
                                const int cx = clampInt(x + dx, 0, w - 1);
                                const int dNorm = std::min(255, static_cast<int>(dRow[cx] * evScale));
                                sad += std::abs(static_cast<int>(bRow[x]) - dNorm);
                            }
                        }
                        if (sad < bestSad) {
                            bestSad = sad;
                            bestDx = dx;
                            bestDy = dy;
                        }
                    }
                }
                gridDx[gy * GRID + gx] = bestDx;
                gridDy[gy * GRID + gx] = bestDy;
            }
        }
    });

    // True Gaussian-filtered half-res base layers for artifact-free Laplacian fusion
    const int hw = std::max(1, w / 2);
    const int hh = std::max(1, h / 2);
    std::vector<float> baseRawLow(static_cast<size_t>(hw) * hh);
    std::vector<float> darkRawLow(static_cast<size_t>(hw) * hh);
    std::vector<float> baseLow(static_cast<size_t>(hw) * hh);
    std::vector<float> darkLow(static_cast<size_t>(hw) * hh);
    std::vector<float> weightLow(static_cast<size_t>(hw) * hh);

    parallelForRows(hh, [&](int y0, int y1) {
        for (int hy = y0; hy < y1; ++hy) {
            const int y = std::min(h - 1, hy * 2);
            const int yP1 = std::min(h - 1, y + 1);
            const int gy = clampInt((y * GRID) / h, 0, GRID - 1);
            for (int hx = 0; hx < hw; ++hx) {
                const int x = std::min(w - 1, hx * 2);
                const int xP1 = std::min(w - 1, x + 1);
                const int gx = clampInt((x * GRID) / w, 0, GRID - 1);
                const int dx = gridDx[gy * GRID + gx];
                const int dy = gridDy[gy * GRID + gx];

                const float bAvg = 0.25f * (
                    baseY[y * w + x] + baseY[y * w + xP1] +
                    baseY[yP1 * w + x] + baseY[yP1 * w + xP1]
                );
                const int cy0 = clampInt(y + dy, 0, h - 1);
                const int cy1 = clampInt(yP1 + dy, 0, h - 1);
                const int cx0 = clampInt(x + dx, 0, w - 1);
                const int cx1 = clampInt(xP1 + dx, 0, w - 1);
                const float dAvg = 0.25f * (
                    dark.y[cy0 * w + cx0] + dark.y[cy0 * w + cx1] +
                    dark.y[cy1 * w + cx0] + dark.y[cy1 * w + cx1]
                );
                baseRawLow[hy * hw + hx] = bAvg;
                darkRawLow[hy * hw + hx] = dAvg;
                // Only engage highlight fusion on true bright highlights/sky (190..242)
                weightLow[hy * hw + hx] = clampFloat((bAvg - 190.0f) / 52.0f, 0.0f, 1.0f);
            }
        }
    });

    auto blurGaussian3x3 = [&](const std::vector<float>& src, std::vector<float>& dst) {
        parallelForRows(hh, [&](int y0, int y1) {
            for (int hy = y0; hy < y1; ++hy) {
                const int yu = std::max(0, hy - 1) * hw;
                const int yc = hy * hw;
                const int yd = std::min(hh - 1, hy + 1) * hw;
                for (int hx = 0; hx < hw; ++hx) {
                    const int xl = std::max(0, hx - 1);
                    const int xr = std::min(hw - 1, hx + 1);
                    dst[yc + hx] = (
                        src[yu + xl] + 2.0f * src[yu + hx] + src[yu + xr] +
                        2.0f * src[yc + xl] + 4.0f * src[yc + hx] + 2.0f * src[yc + xr] +
                        src[yd + xl] + 2.0f * src[yd + hx] + src[yd + xr]
                    ) * (1.0f / 16.0f);
                }
            }
        });
    };
    blurGaussian3x3(baseRawLow, baseLow);
    blurGaussian3x3(darkRawLow, darkLow);

    // Two passes of 5x5 wide smoothing on highlight mask removes tree/rooftop sky halos
    std::vector<float> weightTmp(weightLow.size());
    std::vector<float> weightSmooth(weightLow.size());
    auto blurWeight5x5 = [&](const std::vector<float>& src, std::vector<float>& dst) {
        parallelForRows(hh, [&](int y0, int y1) {
            for (int hy = y0; hy < y1; ++hy) {
                const int hc = hy * hw;
                for (int hx = 0; hx < hw; ++hx) {
                    float sum = 0.0f;
                    for (int dy5 = -2; dy5 <= 2; ++dy5) {
                        const int yy = clampInt(hy + dy5, 0, hh - 1) * hw;
                        for (int dx5 = -2; dx5 <= 2; ++dx5) {
                            sum += src[yy + clampInt(hx + dx5, 0, hw - 1)];
                        }
                    }
                    dst[hc + hx] = sum * (1.0f / 25.0f);
                }
            }
        });
    };
    blurWeight5x5(weightLow, weightTmp);
    blurWeight5x5(weightTmp, weightSmooth);

    parallelForRows(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const int hy = clampInt(y / 2, 0, hh - 1);
            const int gy = clampInt((y * GRID) / h, 0, GRID - 1);
            uint8_t* bRow = baseY.data() + y * w;
            for (int x = 0; x < w; ++x) {
                const int hx = clampInt(x / 2, 0, hw - 1);
                const float wBlend = weightSmooth[hy * hw + hx];
                if (wBlend <= 0.01f) continue;

                const float bBase = baseLow[hy * hw + hx];
                const float dBase = darkLow[hy * hw + hx];
                if (dBase >= bBase - 4.0f) continue;

                const int gx = clampInt((x * GRID) / w, 0, GRID - 1);
                const int cx = clampInt(x + gridDx[gy * GRID + gx], 0, w - 1);
                const int cy = clampInt(y + gridDy[gy * GRID + gx], 0, h - 1);
                const float bFull = bRow[x];
                const float dFull = dark.y[cy * w + cx];
                const float bHigh = bFull - bBase;
                const float dHigh = dFull - dBase;

                const float fusedBase = bBase * (1.0f - wBlend * 0.78f) + dBase * (wBlend * 0.78f);
                const float fusedHigh = (std::abs(dHigh) > std::abs(bHigh)) ? dHigh : (bHigh * (1.0f - wBlend * 0.45f) + dHigh * (wBlend * 0.45f));
                bRow[x] = clampByte(static_cast<int>(fusedBase + fusedHigh + 0.5f));
            }
        }
    });

    // Pull clean sky chroma (deep blue vs clipped white) in fused highlight areas
    parallelForRows(uvH, [&](int y0, int y1) {
        for (int uy = y0; uy < y1; ++uy) {
            const int hy = clampInt(uy, 0, hh - 1);
            const int gy = clampInt((uy * GRID) / uvH, 0, GRID - 1);
            for (int ux = 0; ux < uvW; ++ux) {
                const int hx = clampInt(ux, 0, hw - 1);
                const float wBlend = weightSmooth[hy * hw + hx];
                if (wBlend <= 0.02f) continue;
                const int gx = clampInt((ux * GRID) / uvW, 0, GRID - 1);
                const int cx = clampInt(ux + gridDx[gy * GRID + gx] / 2, 0, uvW - 1);
                const int cy = clampInt(uy + gridDy[gy * GRID + gx] / 2, 0, uvH - 1);
                const int bIdx = uy * uvW + ux;
                const int dIdx = cy * uvW + cx;
                baseU[bIdx] = clampByte(static_cast<int>(baseU[bIdx] * (1.0f - wBlend * 0.65f) + dark.u[dIdx] * (wBlend * 0.65f) + 0.5f));
                baseV[bIdx] = clampByte(static_cast<int>(baseV[bIdx] * (1.0f - wBlend * 0.65f) + dark.v[dIdx] * (wBlend * 0.65f) + 0.5f));
            }
        }
    });
}

void writeRotatedYuvToRgbaBitmap(
    const std::vector<uint8_t>& yPlane,
    const std::vector<uint8_t>& uPlane,
    const std::vector<uint8_t>& vPlane,
    int srcW,
    int srcH,
    int uvW,
    int uvH,
    int rotationDegrees,
    uint32_t* dstRgba,
    int dstW,
    int dstH,
    int dstStridePixels
) {
    const int rot = ((rotationDegrees % 360) + 360) % 360;
    parallelForRows(srcH, [&](int y0, int y1) {
        for (int sy = y0; sy < y1; ++sy) {
            const uint8_t* yRow = yPlane.data() + sy * srcW;
            // Bilinear chroma upsampling prevents 2x2 color stair-stepping on sharp edges
            const float fuy = clampFloat(sy * 0.5f - 0.25f, 0.0f, static_cast<float>(uvH - 1));
            const int uy0 = clampInt(static_cast<int>(fuy), 0, uvH - 1);
            const int uy1 = std::min(uvH - 1, uy0 + 1);
            const float wy = fuy - uy0;
            const uint8_t* uRow0 = uPlane.data() + uy0 * uvW;
            const uint8_t* uRow1 = uPlane.data() + uy1 * uvW;
            const uint8_t* vRow0 = vPlane.data() + uy0 * uvW;
            const uint8_t* vRow1 = vPlane.data() + uy1 * uvW;

            for (int sx = 0; sx < srcW; ++sx) {
                const float fux = clampFloat(sx * 0.5f - 0.25f, 0.0f, static_cast<float>(uvW - 1));
                const int ux0 = clampInt(static_cast<int>(fux), 0, uvW - 1);
                const int ux1 = std::min(uvW - 1, ux0 + 1);
                const float wx = fux - ux0;

                const float uTop = uRow0[ux0] + (uRow0[ux1] - uRow0[ux0]) * wx;
                const float uBot = uRow1[ux0] + (uRow1[ux1] - uRow1[ux0]) * wx;
                const float vTop = vRow0[ux0] + (vRow0[ux1] - vRow0[ux0]) * wx;
                const float vBot = vRow1[ux0] + (vRow1[ux1] - vRow1[ux0]) * wx;

                const int yVal = static_cast<int>(yRow[sx]);
                const int uVal = static_cast<int>(uTop + (uBot - uTop) * wy + 0.5f) - 128;
                const int vVal = static_cast<int>(vTop + (vBot - vTop) * wy + 0.5f) - 128;

                // BT.601 full-range JPEG YUV -> RGB
                const int r = clampInt(yVal + ((359 * vVal) >> 8), 0, 255);
                const int g = clampInt(yVal - ((88 * uVal + 183 * vVal) >> 8), 0, 255);
                const int b = clampInt(yVal + ((454 * uVal) >> 8), 0, 255);

                // Android ARGB_8888 little-endian memory layout is 0xAABBGGRR
                const uint32_t rgba = 0xFF000000u |
                    (static_cast<uint32_t>(b) << 16) |
                    (static_cast<uint32_t>(g) << 8) |
                    static_cast<uint32_t>(r);

                int dx, dy;
                if (rot == 90) {
                    dx = srcH - 1 - sy;
                    dy = sx;
                } else if (rot == 180) {
                    dx = srcW - 1 - sx;
                    dy = srcH - 1 - sy;
                } else if (rot == 270) {
                    dx = sy;
                    dy = srcW - 1 - sx;
                } else {
                    dx = sx;
                    dy = sy;
                }
                if (dx >= 0 && dx < dstW && dy >= 0 && dy < dstH) {
                    dstRgba[dy * dstStridePixels + dx] = rgba;
                }
            }
        }
    });
}

} // namespace

extern "C" {

JNIEXPORT jboolean JNICALL
Java_com_devmayank_znap_NativePhotonicEngine_nativeMergeYuvBurstToBitmap(
    JNIEnv* env,
    jobject /* thiz */,
    jobjectArray jFramePaths,
    jstring jDarkFramePath,
    jint rotationDegrees,
    jobject outBitmap
) {
    if (!jFramePaths || !outBitmap) return JNI_FALSE;
    const jsize count = env->GetArrayLength(jFramePaths);
    if (count <= 0) return JNI_FALSE;

    std::vector<YuvFrame> frames;
    frames.reserve(static_cast<size_t>(count));
    for (jsize i = 0; i < count; ++i) {
        auto jPath = static_cast<jstring>(env->GetObjectArrayElement(jFramePaths, i));
        if (!jPath) continue;
        const char* cPath = env->GetStringUTFChars(jPath, nullptr);
        YuvFrame frame;
        const bool loaded = loadYuvFrameBinary(cPath, frame);
        env->ReleaseStringUTFChars(jPath, cPath);
        env->DeleteLocalRef(jPath);
        if (loaded && (frames.empty() || (frame.width == frames[0].width && frame.height == frames[0].height))) {
            frames.push_back(std::move(frame));
        }
    }
    if (frames.empty()) return JNI_FALSE;

    const int w = frames[0].width;
    const int h = frames[0].height;
    const int uvW = frames[0].uvWidth;
    const int uvH = frames[0].uvHeight;

    // Pick sharpest frame as lucky alignment reference
    int refIdx = 0;
    if (frames.size() > 1) {
        double bestSharp = -1.0;
        for (size_t i = 0; i < frames.size(); ++i) {
            const double sharp = computeCenterSharpness(frames[i]);
            if (sharp > bestSharp) {
                bestSharp = sharp;
                refIdx = static_cast<int>(i);
            }
        }
    }

    const YuvFrame& ref = frames[refIdx];
    const size_t yCount = static_cast<size_t>(w) * h;
    const size_t uvCount = static_cast<size_t>(uvW) * uvH;

    std::vector<uint8_t> finalY(yCount);
    std::vector<uint8_t> finalU(uvCount);
    std::vector<uint8_t> finalV(uvCount);

    if (frames.size() == 1) {
        finalY = ref.y;
        finalU = ref.u;
        finalV = ref.v;
    } else {
        const int numF = static_cast<int>(frames.size());
        std::vector<std::vector<uint8_t>> alignedY(numF);
        alignedY[refIdx] = ref.y;

        std::vector<float> accU(uvCount);
        std::vector<float> accV(uvCount);
        std::vector<float> accWuv(uvCount, 1.5f);
        for (size_t i = 0; i < uvCount; ++i) {
            accU[i] = static_cast<float>(ref.u[i]) * 1.5f;
            accV[i] = static_cast<float>(ref.v[i]) * 1.5f;
        }

        for (int i = 0; i < numF; ++i) {
            if (i == refIdx) continue;
            alignFrameToRef(ref, frames[i], alignedY[i], accU, accV, accWuv);
            std::vector<uint8_t>().swap(frames[i].y);
            std::vector<uint8_t>().swap(frames[i].u);
            std::vector<uint8_t>().swap(frames[i].v);
        }
        std::vector<uint8_t>().swap(frames[refIdx].y);
        std::vector<uint8_t>().swap(frames[refIdx].u);
        std::vector<uint8_t>().swap(frames[refIdx].v);

        mergeBurstDctWiener(alignedY, refIdx, w, h, finalY);
        alignedY.clear();
        applyOpticalMtfLiftY(finalY, w, h);

        for (size_t i = 0; i < uvCount; ++i) {
            finalU[i] = clampByte(static_cast<int>(accU[i] / accWuv[i] + 0.5f));
            finalV[i] = clampByte(static_cast<int>(accV[i] / accWuv[i] + 0.5f));
        }
    }
    frames.clear();

    if (jDarkFramePath != nullptr) {
        const char* cDark = env->GetStringUTFChars(jDarkFramePath, nullptr);
        YuvFrame dark;
        const bool okDark = loadYuvFrameBinary(cDark, dark);
        env->ReleaseStringUTFChars(jDarkFramePath, cDark);
        if (okDark && dark.width == w && dark.height == h) {
            fuseLaplacianHighlightYuv(finalY, finalU, finalV, dark, w, h, uvW, uvH);
        }
    }

    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, outBitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        LOGE("Invalid output bitmap info");
        return JNI_FALSE;
    }

    void* dstVoid = nullptr;
    if (AndroidBitmap_lockPixels(env, outBitmap, &dstVoid) != ANDROID_BITMAP_RESULT_SUCCESS || !dstVoid) {
        return JNI_FALSE;
    }

    auto* dstRgba = static_cast<uint32_t*>(dstVoid);
    const int dstStridePixels = static_cast<int>(info.stride / 4);
    writeRotatedYuvToRgbaBitmap(
        finalY, finalU, finalV,
        w, h, uvW, uvH,
        rotationDegrees,
        dstRgba,
        static_cast<int>(info.width),
        static_cast<int>(info.height),
        dstStridePixels
    );
    AndroidBitmap_unlockPixels(env, outBitmap);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_devmayank_znap_NativePhotonicEngine_nativeApplyPhotonicGrade(
    JNIEnv* env,
    jobject /* thiz */,
    jobject bitmap,
    jfloat awbScale,
    jfloat shadowLift,
    jfloat contrastMix,
    jfloat vibranceBoost,
    jfloat clarityAmount,
    jfloat sharpenAmount,
    jboolean highlightProtect,
    jfloatArray jDepthMap,
    jint depthW,
    jint depthH,
    jfloat leicaLook,
    jfloat denoiseStrength
) {
    if (!bitmap) return JNI_FALSE;
    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        return JNI_FALSE;
    }

    void* pxVoid = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pxVoid) != ANDROID_BITMAP_RESULT_SUCCESS || !pxVoid) {
        return JNI_FALSE;
    }

    std::vector<float> depthVec;
    if (jDepthMap != nullptr && depthW > 1 && depthH > 1) {
        const jsize dLen = env->GetArrayLength(jDepthMap);
        if (dLen >= depthW * depthH) {
            depthVec.resize(static_cast<size_t>(depthW) * depthH);
            env->GetFloatArrayRegion(jDepthMap, 0, depthW * depthH, depthVec.data());
        }
    }
    const bool hasDepth = !depthVec.empty();

    const int w = static_cast<int>(info.width);
    const int h = static_cast<int>(info.height);
    const int stridePx = static_cast<int>(info.stride / 4);
    auto* pixels = static_cast<uint32_t*>(pxVoid);

    // 1. Sample histogram + neutral-only AWB statistics on ~512x512 grid
    int hist[256] = {0};
    double sumR = 0.0, sumG = 0.0, sumB = 0.0;
    long long neutralCount = 0;
    long long sampleCount = 0;
    const int stepX = std::max(1, w / 512);
    const int stepY = std::max(1, h / 512);

    for (int y = 0; y < h; y += stepY) {
        const uint32_t* row = pixels + y * stridePx;
        for (int x = 0; x < w; x += stepX) {
            const uint32_t p = row[x];
            const int r = static_cast<int>(p & 0xFFu);
            const int g = static_cast<int>((p >> 8) & 0xFFu);
            const int b = static_cast<int>((p >> 16) & 0xFFu);
            const int luma = clampInt((77 * r + 150 * g + 29 * b) >> 8, 0, 255);
            hist[luma]++;
            const int maxC = std::max({r, g, b});
            const int minC = std::min({r, g, b});
            if (luma >= 48 && luma <= 228 && (maxC - minC) <= 28) {
                sumR += r;
                sumG += g;
                sumB += b;
                neutralCount++;
            }
            sampleCount++;
        }
    }

    // Compute 1st & 99th percentiles for true black floor + highlight headroom
    int blackPoint = 0, whitePoint = 255;
    long long cum = 0;
    const long long loTarget = std::max(1LL, sampleCount / 100);
    const long long hiTarget = std::max(loTarget + 1, (sampleCount * 99) / 100);
    for (int i = 0; i < 256; ++i) {
        cum += hist[i];
        if (blackPoint == 0 && cum >= loTarget) blackPoint = i;
        if (cum >= hiTarget) {
            whitePoint = i;
            break;
        }
    }
    blackPoint = clampInt(blackPoint, 0, 24);
    whitePoint = clampInt(whitePoint, 200, 255);

    double lumaSum = 0.0;
    for (int i = 0; i < 256; ++i) lumaSum += i * hist[i];
    const float meanLuma = sampleCount > 0 ? static_cast<float>(lumaSum / (255.0 * sampleCount)) : 0.45f;

    const float leicaClamped = clampFloat(leicaLook, 0.0f, 1.0f);

    // Conservative neutral-only AWB so warm indoor lighting never swings cold blue
    float rGain = 1.0f, gGain = 1.0f, bGain = 1.0f;
    if (neutralCount >= std::max(32LL, sampleCount / 25) &&
        sumR > 10.0 && sumG > 10.0 && sumB > 10.0 && awbScale > 0.0f) {
        const double avg = (sumR + sumG + sumB) / 3.0;
        rGain = clampFloat(1.0f + (static_cast<float>(avg / sumR) - 1.0f) * awbScale, 0.94f, 1.05f);
        gGain = clampFloat(1.0f + (static_cast<float>(avg / sumG) - 1.0f) * awbScale, 0.96f, 1.04f);
        bGain = clampFloat(1.0f + (static_cast<float>(avg / sumB) - 1.0f) * awbScale, 0.93f, 1.04f);
    }
    if (leicaClamped > 0.01f) {
        // Subtle Leica Authentic warm-earth color bias (never alters HDR when leicaLook == 0)
        rGain = clampFloat(rGain * (1.0f + 0.016f * leicaClamped), 0.94f, 1.07f);
        bGain = clampFloat(bGain * (1.0f - 0.014f * leicaClamped), 0.91f, 1.04f);
    }

    // 2. Build 256-entry Filmic S-Curve + Deep Black Floor + True Deep-Shadow-Only Lift LUT
    int toneLut[256];
    const bool pureDenoiseOnly =
        (awbScale <= 0.001f && shadowLift <= 0.001f && contrastMix <= 0.001f &&
         !highlightProtect && leicaClamped <= 0.01f);
    if (pureDenoiseOnly) {
        for (int i = 0; i < 256; ++i) toneLut[i] = i;
    } else {
        const float effectiveLift = shadowLift * (meanLuma < 0.34f ? 1.0f : (meanLuma > 0.52f ? 0.25f : 0.55f));
        const float blackShift = blackPoint * 0.72f + 3.2f * leicaClamped;
        const float shoulderKnee = 0.74f - 0.04f * leicaClamped;
        const float rangeScale = 255.0f / std::max(182.0f, static_cast<float>(whitePoint) - blackShift);

        for (int i = 0; i < 256; ++i) {
            const float stretched = clampFloat((static_cast<float>(i) - blackShift) * rangeScale / 255.0f, 0.0f, 1.0f);
            // Guard highlights strongly so sky & clouds never clip white
            const float hiGuard = highlightProtect ? clampFloat((0.52f - stretched) / 0.20f, 0.0f, 1.0f) : 1.0f;
            // True deep-shadow-only lift curve: (1-x)^3 * x peaks at x=0.25 and leaves midtones rich
            const float inv = 1.0f - stretched;
            const float shadowCurve = stretched * inv * inv * inv * 5.2f;
            const float lifted = clampFloat(stretched + effectiveLift * hiGuard * shadowCurve, 0.0f, 1.0f);
            // Filmic S-curve contrast + smooth Leica analog highlight shoulder
            const float sCurve = lifted * lifted * (3.0f - 2.0f * lifted);
            float toned = lifted * (1.0f - contrastMix) + sCurve * contrastMix;
            if (toned > shoulderKnee) {
                const float excess = toned - shoulderKnee;
                toned = shoulderKnee + (excess / (1.0f + excess * (0.70f + 0.18f * leicaClamped))) * (0.98f - 0.02f * leicaClamped);
            }
            toneLut[i] = clampInt(static_cast<int>(toned * 255.0f + 0.5f), 0, 255);
        }
    }

    // 3. Extract fast luma plane, run LUT-based Edge-Preserving Bilateral Luma Denoise, then build structure planes
    const float dStrength = clampFloat(denoiseStrength, 0.0f, 2.0f);
    const size_t totalPx = static_cast<size_t>(w) * h;
    std::vector<uint32_t> srcPixels(totalPx);
    std::vector<uint8_t> rawLumaPlane(totalPx);
    std::vector<uint8_t> cleanLumaPlane(totalPx);
    std::vector<uint8_t> mean3Plane(totalPx);
    std::vector<uint8_t> mean5Plane(totalPx);

    parallelForRows(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const uint32_t* row = pixels + y * stridePx;
            uint32_t* sCopy = srcPixels.data() + static_cast<size_t>(y) * w;
            uint8_t* lRow = rawLumaPlane.data() + static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                const uint32_t p = row[x];
                sCopy[x] = p;
                const int r = static_cast<int>(p & 0xFFu);
                const int g = static_cast<int>((p >> 8) & 0xFFu);
                const int b = static_cast<int>((p >> 16) & 0xFFu);
                lRow[x] = clampByte((77 * r + 150 * g + 29 * b) >> 8);
            }
        }
    });

    int wLumaLut[256];
    int wShadowLumaLut[256];
    int wChromaLut[256];
    const float sigmaLuma = 6.5f + 7.5f * dStrength;
    const float sigmaShadowLuma = 10.5f + 9.5f * dStrength;
    const float sigmaChroma = 14.0f + 11.0f * dStrength;
    const float inv2SigL = 1.0f / (2.0f * sigmaLuma * sigmaLuma);
    const float inv2SigSL = 1.0f / (2.0f * sigmaShadowLuma * sigmaShadowLuma);
    const float inv2SigC = 1.0f / (2.0f * sigmaChroma * sigmaChroma);
    for (int d = 0; d < 256; ++d) {
        const float d2 = static_cast<float>(d * d);
        wLumaLut[d] = clampInt(static_cast<int>(std::exp(-d2 * inv2SigL) * 256.0f + 0.5f), 0, 256);
        wShadowLumaLut[d] = clampInt(static_cast<int>(std::exp(-d2 * inv2SigSL) * 256.0f + 0.5f), 0, 256);
        wChromaLut[d] = clampInt(static_cast<int>(std::exp(-d2 * inv2SigC) * 256.0f + 0.5f), 0, 256);
    }

    if (dStrength <= 0.05f) {
        cleanLumaPlane = rawLumaPlane;
    } else {
        const bool wideZoomClean = (dStrength >= 1.15f);
        parallelForRows(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const size_t rU2 = static_cast<size_t>(std::max(0, y - 2)) * w;
                const size_t rU = static_cast<size_t>(std::max(0, y - 1)) * w;
                const size_t rC = static_cast<size_t>(y) * w;
                const size_t rD = static_cast<size_t>(std::min(h - 1, y + 1)) * w;
                const size_t rD2 = static_cast<size_t>(std::min(h - 1, y + 2)) * w;
                uint8_t* dstRow = cleanLumaPlane.data() + rC;
                for (int x = 0; x < w; ++x) {
                    const int xl = std::max(0, x - 1);
                    const int xr = std::min(w - 1, x + 1);
                    const int c = rawLumaPlane[rC + x];
                    const int* lut = (c < 76) ? wShadowLumaLut : wLumaLut;
                    const int samples[9] = {
                        rawLumaPlane[rU + xl], rawLumaPlane[rU + x], rawLumaPlane[rU + xr],
                        rawLumaPlane[rC + xl], c,                    rawLumaPlane[rC + xr],
                        rawLumaPlane[rD + xl], rawLumaPlane[rD + x], rawLumaPlane[rD + xr]
                    };
                    // Center weight 256, cross neighbors spatial weight ~192, diag ~128
                    int sumVal = c * 256;
                    int sumWt = 256;
                    for (int k = 0; k < 9; ++k) {
                        if (k == 4) continue;
                        const int s = samples[k];
                        const int sp = (k == 1 || k == 3 || k == 5 || k == 7) ? 3 : 2;
                        const int wt = (lut[std::abs(s - c)] * sp) >> 2;
                        sumVal += s * wt;
                        sumWt += wt;
                    }
                    if (wideZoomClean) {
                        const int xl2 = std::max(0, x - 2);
                        const int xr2 = std::min(w - 1, x + 2);
                        const int wideTaps[4] = {
                            rawLumaPlane[rU2 + x], rawLumaPlane[rD2 + x],
                            rawLumaPlane[rC + xl2], rawLumaPlane[rC + xr2]
                        };
                        for (int s : wideTaps) {
                            const int wt = lut[std::abs(s - c)] >> 1;
                            sumVal += s * wt;
                            sumWt += wt;
                        }
                    }
                    dstRow[x] = clampByte((sumVal + (sumWt >> 1)) / std::max(1, sumWt));
                }
            }
        });
    }

    parallelForRows(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const size_t rUp = static_cast<size_t>(std::max(0, y - 1)) * w;
            const size_t rCur = static_cast<size_t>(y) * w;
            const size_t rDn = static_cast<size_t>(std::min(h - 1, y + 1)) * w;
            uint8_t* m3Row = mean3Plane.data() + rCur;
            for (int x = 0; x < w; ++x) {
                const int xl = std::max(0, x - 1);
                const int xr = std::min(w - 1, x + 1);
                m3Row[x] = static_cast<uint8_t>((
                    cleanLumaPlane[rUp + xl] + cleanLumaPlane[rUp + x] + cleanLumaPlane[rUp + xr] +
                    cleanLumaPlane[rCur + xl] + cleanLumaPlane[rCur + x] + cleanLumaPlane[rCur + xr] +
                    cleanLumaPlane[rDn + xl] + cleanLumaPlane[rDn + x] + cleanLumaPlane[rDn + xr]
                ) / 9);
            }
        }
    });

    // Second + third 3x3 passes yield a ~7x7 local structure envelope so subtle 2-6px object textures pop
    std::vector<uint8_t> mean7Plane(totalPx);
    parallelForRows(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const size_t rUp = static_cast<size_t>(std::max(0, y - 1)) * w;
            const size_t rCur = static_cast<size_t>(y) * w;
            const size_t rDn = static_cast<size_t>(std::min(h - 1, y + 1)) * w;
            uint8_t* m5Row = mean5Plane.data() + rCur;
            for (int x = 0; x < w; ++x) {
                const int xl = std::max(0, x - 1);
                const int xr = std::min(w - 1, x + 1);
                m5Row[x] = static_cast<uint8_t>((
                    mean3Plane[rUp + xl] + mean3Plane[rUp + x] + mean3Plane[rUp + xr] +
                    mean3Plane[rCur + xl] + mean3Plane[rCur + x] + mean3Plane[rCur + xr] +
                    mean3Plane[rDn + xl] + mean3Plane[rDn + x] + mean3Plane[rDn + xr]
                ) / 9);
            }
        }
    });
    parallelForRows(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const size_t rUp = static_cast<size_t>(std::max(0, y - 1)) * w;
            const size_t rCur = static_cast<size_t>(y) * w;
            const size_t rDn = static_cast<size_t>(std::min(h - 1, y + 1)) * w;
            uint8_t* m7Row = mean7Plane.data() + rCur;
            for (int x = 0; x < w; ++x) {
                const int xl = std::max(0, x - 1);
                const int xr = std::min(w - 1, x + 1);
                m7Row[x] = static_cast<uint8_t>((
                    mean5Plane[rUp + xl] + mean5Plane[rUp + x] + mean5Plane[rUp + xr] +
                    mean5Plane[rCur + xl] + mean5Plane[rCur + x] + mean5Plane[rCur + xr] +
                    mean5Plane[rDn + xl] + mean5Plane[rDn + x] + mean5Plane[rDn + xr]
                ) / 9);
            }
        }
    });

    const int rGainFx = static_cast<int>(rGain * 256.0f + 0.5f);
    const int gGainFx = static_cast<int>(gGain * 256.0f + 0.5f);
    const int bGainFx = static_cast<int>(bGain * 256.0f + 0.5f);

    // 4. Multi-threaded grade: Joint Bilateral Chroma Clean + AWB + Filmic LUT + Depth Pop + Leica Vignette + Acutance
    const float halfW = std::max(1.0f, w * 0.5f);
    const float halfH = std::max(1.0f, h * 0.5f);
    parallelForRows(h, [&](int y0, int y1) {
        const float depthScaleX = hasDepth ? static_cast<float>(depthW - 1) / std::max(1, w - 1) : 0.0f;
        const float depthScaleY = hasDepth ? static_cast<float>(depthH - 1) / std::max(1, h - 1) : 0.0f;
        for (int y = y0; y < y1; ++y) {
            const float normY = (static_cast<float>(y) - halfH) / halfH;
            const float normY2 = normY * normY;
            const size_t rowBase = static_cast<size_t>(y) * w;
            const size_t rowUp = static_cast<size_t>(std::max(0, y - 1)) * w;
            const size_t rowDn = static_cast<size_t>(std::min(h - 1, y + 1)) * w;
            const size_t rowU2 = static_cast<size_t>(std::max(0, y - 2)) * w;
            const size_t rowD2 = static_cast<size_t>(std::min(h - 1, y + 2)) * w;
            uint32_t* outRow = pixels + y * stridePx;

            int dy0 = 0, dy1 = 0;
            float dfy = 0.0f;
            if (hasDepth) {
                const float dy = y * depthScaleY;
                dy0 = clampInt(static_cast<int>(dy), 0, depthH - 1);
                dy1 = std::min(depthH - 1, dy0 + 1);
                dfy = dy - dy0;
            }

            for (int x = 0; x < w; ++x) {
                const int xl = std::max(0, x - 1);
                const int xr = std::min(w - 1, x + 1);

                const uint8_t cL = cleanLumaPlane[rowBase + x];
                const uint8_t l1 = cleanLumaPlane[rowUp + x];
                const uint8_t l3 = cleanLumaPlane[rowBase + xl];
                const uint8_t l4 = cleanLumaPlane[rowBase + xr];
                const uint8_t l6 = cleanLumaPlane[rowDn + x];

                const int mean3 = mean3Plane[rowBase + x];
                const int mean7 = mean7Plane[rowBase + x];
                const int minN = std::min({cL, l1, l3, l4, l6});
                const int maxN = std::max({cL, l1, l3, l4, l6});
                const int edgeSpread = maxN - minN;

                float fgPop = 0.5f;
                if (hasDepth) {
                    const float dx = x * depthScaleX;
                    const int dx0 = clampInt(static_cast<int>(dx), 0, depthW - 1);
                    const int dx1 = std::min(depthW - 1, dx0 + 1);
                    const float dfx = dx - dx0;
                    const float d00 = depthVec[dy0 * depthW + dx0];
                    const float d10 = depthVec[dy0 * depthW + dx1];
                    const float d01 = depthVec[dy1 * depthW + dx0];
                    const float d11 = depthVec[dy1 * depthW + dx1];
                    const float dVal = (d00 + (d10 - d00) * dfx) * (1.0f - dfy) + (d01 + (d11 - d01) * dfx) * dfy;
                    const float t = clampFloat((dVal - 0.36f) / 0.42f, 0.0f, 1.0f);
                    fgPop = t * t * (3.0f - 2.0f * t);
                }

                const int origTone = toneLut[cL];
                const float fineDetail = static_cast<float>(cL - mean3);
                const float mediumTexture = static_cast<float>(mean3 - mean7);

                const float depthClarityMult = hasDepth ? (0.86f + 0.30f * fgPop) : 1.0f;
                const float depthKeyOffset = hasDepth
                    ? ((fgPop - 0.38f) * 11.0f * (origTone / 255.0f) * (1.0f - origTone / 255.0f) * 4.0f)
                    : 0.0f;

                const float localFlatThresh = 6.5f + 4.5f * dStrength + (cL < 72 ? (72.0f - cL) * 0.08f : 0.0f);
                int targetLuma;
                if (edgeSpread <= localFlatThresh) {
                    const float bgBoost = hasDepth ? (1.0f + (1.0f - fgPop) * 0.25f) : 1.0f;
                    const float smoothMix = clampFloat(0.45f * bgBoost * (1.0f - edgeSpread / (localFlatThresh + 1.0f)), 0.0f, 0.65f);
                    targetLuma = static_cast<int>(origTone + depthKeyOffset - fineDetail * smoothMix + 0.5f);
                } else {
                    const float fineGate = clampFloat((edgeSpread - localFlatThresh) / 12.0f, 0.0f, 1.0f);
                    const float structGate = clampFloat((std::abs(mediumTexture) - 2.0f) / 7.0f, 0.20f, 1.0f) * fineGate;
                    const int shadowScale = cL <= 28 ? 52 : (cL >= 92 ? 256 : 52 + ((cL - 28) * 204) / 64);
                    const float sharpDelta = (fineDetail * (sharpenAmount * (shadowScale / 256.0f) * fineGate) +
                        mediumTexture * (clarityAmount * 1.20f * structGate)) * depthClarityMult;
                    targetLuma = static_cast<int>(origTone + depthKeyOffset + sharpDelta + 0.5f);
                    const int margin = clampInt(3 + edgeSpread / 2, 4, 11);
                    targetLuma = clampInt(targetLuma, std::max(0, toneLut[minN] - margin), std::min(255, toneLut[maxN] + margin));
                }

                // Leica M-style radial optical vignette (0.0 on HDR, natural corner falloff on DCT)
                if (leicaClamped > 0.01f) {
                    const float normX = (static_cast<float>(x) - halfW) / halfW;
                    const float r2 = normX * normX + normY2;
                    const float tVig = clampFloat((r2 - 0.25f) / 1.55f, 0.0f, 1.0f);
                    const float smoothVig = tVig * tVig * (3.0f - 2.0f * tVig);
                    const float shadowGuard = clampFloat(targetLuma / 48.0f, 0.25f, 1.0f);
                    const float vigMult = 1.0f - 0.19f * leicaClamped * smoothVig * shadowGuard;
                    targetLuma = clampInt(static_cast<int>(targetLuma * vigMult + 0.5f), 0, 255);
                }

                // 5x5 sparse Joint Bilateral Chroma Smoothing guided by raw luminance edges
                int r, g, b;
                if (dStrength <= 0.05f) {
                    const uint32_t p = srcPixels[rowBase + x];
                    r = static_cast<int>(p & 0xFFu);
                    g = static_cast<int>((p >> 8) & 0xFFu);
                    b = static_cast<int>((p >> 16) & 0xFFu);
                } else {
                    const int xL2 = std::max(0, x - 2);
                    const int xR2 = std::min(w - 1, x + 2);
                    const uint32_t cP = srcPixels[rowBase + x];
                    const int rawC = rawLumaPlane[rowBase + x];
                    const int tapX[9] = { xL2, x, xR2, xL2, x, xR2, xL2, x, xR2 };
                    const size_t tapRow[9] = { rowU2, rowU2, rowU2, rowBase, rowBase, rowBase, rowD2, rowD2, rowD2 };
                    int sumCr = (static_cast<int>(cP & 0xFFu) - rawC) * 256;
                    int sumCg = (static_cast<int>((cP >> 8) & 0xFFu) - rawC) * 256;
                    int sumCb = (static_cast<int>((cP >> 16) & 0xFFu) - rawC) * 256;
                    int sumCw = 256;
                    for (int k = 0; k < 9; ++k) {
                        if (k == 4) continue;
                        const size_t idx = tapRow[k] + tapX[k];
                        const int lN = rawLumaPlane[idx];
                        const int wt = wChromaLut[std::abs(lN - rawC)];
                        const uint32_t nP = srcPixels[idx];
                        sumCr += (static_cast<int>(nP & 0xFFu) - lN) * wt;
                        sumCg += (static_cast<int>((nP >> 8) & 0xFFu) - lN) * wt;
                        sumCb += (static_cast<int>((nP >> 16) & 0xFFu) - lN) * wt;
                        sumCw += wt;
                    }
                    r = clampInt(rawC + sumCr / sumCw, 0, 255);
                    g = clampInt(rawC + sumCg / sumCw, 0, 255);
                    b = clampInt(rawC + sumCb / sumCw, 0, 255);
                }

                r = clampInt((r * rGainFx) >> 8, 0, 255);
                g = clampInt((g * gGainFx) >> 8, 0, 255);
                b = clampInt((b * bGainFx) >> 8, 0, 255);

                // Stock-punchy / Leica-authentic vibrance while guarding neutral walls, skin & cool shadows
                if (vibranceBoost > 0.5f && cL > 32 && cL < 238) {
                    const int maxC = std::max({r, g, b});
                    const int minC = std::min({r, g, b});
                    const int sat = maxC - minC;
                    if (sat > 24 && sat < 220) {
                        const float neutralRamp = clampFloat((sat - 24.0f) / 30.0f, 0.0f, 1.0f);
                        const float shadowAtten = clampFloat((cL - 32.0f) / 52.0f, 0.0f, 1.0f);
                        const bool looksLikeSkin = (r > g && g >= b && (r - b) < 110 && (r - g) > 8);
                        const bool faintCoolTint = (b > r + 4 && b >= g && sat < 54);
                        const float hiSatDamp = (leicaClamped > 0.01f && cL > 180)
                            ? (1.0f - 0.35f * leicaClamped * clampFloat((cL - 180.0f) / 60.0f, 0.0f, 1.0f))
                            : 1.0f;
                        const float tintAtten = faintCoolTint ? 0.25f : (looksLikeSkin ? 0.35f : 1.08f);
                        const float boost = (1.0f - (sat / 285.0f)) * (vibranceBoost / 128.0f) *
                            neutralRamp * shadowAtten * tintAtten * hiSatDamp;
                        const float mid = (r + g + b) * (1.0f / 3.0f);
                        r = clampInt(static_cast<int>(mid + (r - mid) * (1.0f + boost)), 0, 255);
                        g = clampInt(static_cast<int>(mid + (g - mid) * (1.0f + boost)), 0, 255);
                        b = clampInt(static_cast<int>(mid + (b - mid) * (1.0f + boost)), 0, 255);
                    }
                }

                // Shift RGB proportionally by exact targetLuma delta
                const int curLuma = (77 * r + 150 * g + 29 * b) >> 8;
                const int delta = targetLuma - curLuma;
                r = clampInt(r + delta, 0, 255);
                g = clampInt(g + delta, 0, 255);
                b = clampInt(b + delta, 0, 255);

                outRow[x] = 0xFF000000u |
                    (static_cast<uint32_t>(b) << 16) |
                    (static_cast<uint32_t>(g) << 8) |
                    static_cast<uint32_t>(r);
            }
        }
    });

    AndroidBitmap_unlockPixels(env, bitmap);
    return JNI_TRUE;
}

JNIEXPORT jboolean JNICALL
Java_com_devmayank_znap_NativePhotonicEngine_nativeApplyOpticalDeblur(
    JNIEnv* env,
    jobject /* thiz */,
    jobject bitmap,
    jint iterations
) {
    if (!bitmap) return JNI_FALSE;
    AndroidBitmapInfo info;
    if (AndroidBitmap_getInfo(env, bitmap, &info) != ANDROID_BITMAP_RESULT_SUCCESS ||
        info.format != ANDROID_BITMAP_FORMAT_RGBA_8888) {
        return JNI_FALSE;
    }

    void* pxVoid = nullptr;
    if (AndroidBitmap_lockPixels(env, bitmap, &pxVoid) != ANDROID_BITMAP_RESULT_SUCCESS || !pxVoid) {
        return JNI_FALSE;
    }

    const int fullW = static_cast<int>(info.width);
    const int fullH = static_cast<int>(info.height);
    const int stridePx = static_cast<int>(info.stride / 4);
    auto* pixels = static_cast<uint32_t*>(pxVoid);

    // Work on <= 1536px grid then transfer residual bilinearly for fast (<200ms) 16MP crispness
    const int longest = std::max(fullW, fullH);
    const int maxWork = 1536;
    const int w = longest > maxWork ? std::max(1, (fullW * maxWork) / longest) : fullW;
    const int h = longest > maxWork ? std::max(1, (fullH * maxWork) / longest) : fullH;
    const size_t count = static_cast<size_t>(w) * h;

    std::vector<float> origLuma(count);
    std::vector<float> estLuma(count);
    std::vector<float> tmpBuf(count);
    std::vector<float> blurBuf(count);
    std::vector<float> ratioBuf(count);

    parallelForRows(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const int fy = (h == fullH) ? y : clampInt((y * (fullH - 1)) / std::max(1, h - 1), 0, fullH - 1);
            const uint32_t* fRow = pixels + fy * stridePx;
            float* oRow = origLuma.data() + static_cast<size_t>(y) * w;
            float* eRow = estLuma.data() + static_cast<size_t>(y) * w;
            for (int x = 0; x < w; ++x) {
                const int fx = (w == fullW) ? x : clampInt((x * (fullW - 1)) / std::max(1, w - 1), 0, fullW - 1);
                const uint32_t p = fRow[fx];
                const float r = static_cast<float>(p & 0xFFu);
                const float g = static_cast<float>((p >> 8) & 0xFFu);
                const float b = static_cast<float>((p >> 16) & 0xFFu);
                const float l = std::max(1.0f, 0.299f * r + 0.587f * g + 0.114f * b);
                oRow[x] = l;
                eRow[x] = l;
            }
        }
    });

    auto blurSeparable = [&](const std::vector<float>& src, std::vector<float>& dst) {
        parallelForRows(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const float* sRow = src.data() + static_cast<size_t>(y) * w;
                float* tRow = tmpBuf.data() + static_cast<size_t>(y) * w;
                for (int x = 0; x < w; ++x) {
                    const int xl = std::max(0, x - 1);
                    const int xr = std::min(w - 1, x + 1);
                    tRow[x] = 0.20f * sRow[xl] + 0.60f * sRow[x] + 0.20f * sRow[xr];
                }
            }
        });
        parallelForRows(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const float* tu = tmpBuf.data() + static_cast<size_t>(std::max(0, y - 1)) * w;
                const float* tc = tmpBuf.data() + static_cast<size_t>(y) * w;
                const float* td = tmpBuf.data() + static_cast<size_t>(std::min(h - 1, y + 1)) * w;
                float* dRow = dst.data() + static_cast<size_t>(y) * w;
                for (int x = 0; x < w; ++x) {
                    dRow[x] = 0.20f * tu[x] + 0.60f * tc[x] + 0.20f * td[x];
                }
            }
        });
    };

    const int safeIters = clampInt(iterations, 1, 6);
    for (int it = 0; it < safeIters; ++it) {
        blurSeparable(estLuma, blurBuf);
        parallelForRows(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const size_t row = static_cast<size_t>(y) * w;
                for (int x = 0; x < w; ++x) {
                    const size_t idx = row + x;
                    ratioBuf[idx] = clampFloat(origLuma[idx] / std::max(1.0f, blurBuf[idx]), 0.72f, 1.36f);
                }
            }
        });
        blurSeparable(ratioBuf, blurBuf);
        parallelForRows(h, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                const size_t row = static_cast<size_t>(y) * w;
                for (int x = 0; x < w; ++x) {
                    const size_t idx = row + x;
                    estLuma[idx] = clampFloat(estLuma[idx] * blurBuf[idx], 1.0f, 255.0f);
                }
            }
        });
    }

    // Compute noise-gated + neighbor de-ringed luminance delta on working grid
    std::vector<float> deltaGrid(count);
    parallelForRows(h, [&](int y0, int y1) {
        for (int y = y0; y < y1; ++y) {
            const size_t row = static_cast<size_t>(y) * w;
            const size_t yu = static_cast<size_t>(std::max(0, y - 1)) * w;
            const size_t yd = static_cast<size_t>(std::min(h - 1, y + 1)) * w;
            for (int x = 0; x < w; ++x) {
                const int xl = std::max(0, x - 1);
                const int xr = std::min(w - 1, x + 1);
                const size_t idx = row + x;
                const float cL = origLuma[idx];
                const float minN = std::min({cL, origLuma[yu + x], origLuma[yd + x], origLuma[row + xl], origLuma[row + xr]});
                const float maxN = std::max({cL, origLuma[yu + x], origLuma[yd + x], origLuma[row + xl], origLuma[row + xr]});
                const float edgeWeight = clampFloat((maxN - minN - 3.0f) / 13.0f, 0.18f, 1.0f);
                const float target = clampFloat(cL + (estLuma[idx] - cL) * edgeWeight, minN - 3.0f, maxN + 3.0f);
                deltaGrid[idx] = clampFloat(target - cL, -42.0f, 42.0f);
            }
        }
    });

    // Bilinear transfer back onto full RGBA bitmap
    parallelForRows(fullH, [&](int y0, int y1) {
        const float denomY = static_cast<float>(std::max(1, fullH - 1));
        const float denomX = static_cast<float>(std::max(1, fullW - 1));
        for (int y = y0; y < y1; ++y) {
            const float sy = (y / denomY) * (h - 1);
            const int gy0 = clampInt(static_cast<int>(sy), 0, h - 1);
            const int gy1 = std::min(h - 1, gy0 + 1);
            const float fy = sy - gy0;
            const size_t gRow0 = static_cast<size_t>(gy0) * w;
            const size_t gRow1 = static_cast<size_t>(gy1) * w;
            uint32_t* outRow = pixels + y * stridePx;

            for (int x = 0; x < fullW; ++x) {
                const float sx = (x / denomX) * (w - 1);
                const int gx0 = clampInt(static_cast<int>(sx), 0, w - 1);
                const int gx1 = std::min(w - 1, gx0 + 1);
                const float fx = sx - gx0;

                const float d00 = deltaGrid[gRow0 + gx0];
                const float d10 = deltaGrid[gRow0 + gx1];
                const float d01 = deltaGrid[gRow1 + gx0];
                const float d11 = deltaGrid[gRow1 + gx1];
                const float dTop = d00 + (d10 - d00) * fx;
                const float dBot = d01 + (d11 - d01) * fx;
                const int delta = static_cast<int>(std::lround(dTop + (dBot - dTop) * fy));

                const uint32_t p = outRow[x];
                const int r = clampInt(static_cast<int>(p & 0xFFu) + delta, 0, 255);
                const int g = clampInt(static_cast<int>((p >> 8) & 0xFFu) + delta, 0, 255);
                const int b = clampInt(static_cast<int>((p >> 16) & 0xFFu) + delta, 0, 255);

                outRow[x] = 0xFF000000u |
                    (static_cast<uint32_t>(b) << 16) |
                    (static_cast<uint32_t>(g) << 8) |
                    static_cast<uint32_t>(r);
            }
        }
    });

    AndroidBitmap_unlockPixels(env, bitmap);
    return JNI_TRUE;
}

} // extern "C"
