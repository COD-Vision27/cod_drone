#pragma once

#include "core/sample_header.hpp"

#include <Eigen/Core>

#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace airplan::core {

enum class PixelEncoding { Mono8, Rgb8, Bgr8, Uint16LE, Float32LE };


class RasterBuffer {
public:
    // Moving the byte vector transfers ownership. Copying the buffer shares read-only storage.
    RasterBuffer(std::size_t width_px, std::size_t height_px, std::size_t row_stride_bytes,
                 PixelEncoding encoding, std::vector<std::uint8_t> bytes)
        : width_px_(width_px), height_px_(height_px), row_stride_bytes_(row_stride_bytes),
          encoding_(encoding) {

        const auto pixel_bytes = BytesPerPixel(encoding);
        if (width_px == 0 || height_px == 0 || width_px > row_stride_bytes / pixel_bytes) {
            throw std::invalid_argument("raster dimensions do not fit the row stride");
        }
        const auto row_bytes = width_px * pixel_bytes;
        // A row can have trailing padding. The final row needs only its pixels.
        if (bytes.size() < row_bytes || height_px - 1 > (bytes.size() - row_bytes) / row_stride_bytes) {
            throw std::invalid_argument("raster buffer is shorter than its layout");
        }
        bytes_ = std::make_shared<const std::vector<std::uint8_t>>(std::move(bytes));

    }

    [[nodiscard]] std::size_t width_px() const { return width_px_; }
    [[nodiscard]] std::size_t height_px() const { return height_px_; }
    [[nodiscard]] std::size_t row_stride_bytes() const { return row_stride_bytes_; }
    [[nodiscard]] PixelEncoding encoding() const { return encoding_; }

    // Raw immutable storage access (preserves exact row stride and any trailing bytes).
    [[nodiscard]] const std::uint8_t* data() const {
        if (!bytes_) {
            throw std::logic_error("raster buffer has been moved from");
        }
        return bytes_->data();
    }

    [[nodiscard]] std::size_t size_bytes() const {
        if (!bytes_) {
            throw std::logic_error("raster buffer has been moved from");
        }
        return bytes_->size();
    }

    // The returned pointer borrows storage from this buffer or another owning copy.
    [[nodiscard]] const std::uint8_t* RowData(std::size_t row) const {
        if (row >= height_px_) {
            throw std::out_of_range("raster row out of range");
        }
        if (!bytes_) {
            throw std::logic_error("raster buffer has been moved from");
        }
        return bytes_->data() + row * row_stride_bytes_;
    }

private:
    static std::size_t BytesPerPixel(PixelEncoding encoding) {
        switch (encoding) {
            case PixelEncoding::Mono8: return 1;
            case PixelEncoding::Rgb8:
            case PixelEncoding::Bgr8: return 3;
            case PixelEncoding::Uint16LE: return 2;
            case PixelEncoding::Float32LE: return 4;
        }
        throw std::invalid_argument("unknown pixel encoding");
    }

    std::size_t width_px_; //图像宽，单位为像素
    std::size_t height_px_; //图像高，单位为像素
    std::size_t row_stride_bytes_;// 相邻两行起始地址之间的字节数
    PixelEncoding encoding_; //像素的编码格式
    std::shared_ptr<const std::vector<std::uint8_t>> bytes_;// 实际存储图像数据的内存
};

struct ImageFrame {
    sample_header header;
    std::string calibration_id;
    std::optional<RasterBuffer> pixels;
};



//OpticalAxis：光轴深度(表示目标点在相机光轴（通常为 Z 轴）方向上的距离)
//AlongRay: 沿射线距离(表示从相机光心出发，沿观测射线到达目标点的实际直线距离。)
enum class DepthDistanceModel { OpticalAxis, AlongRay };

struct DepthFrame {
    sample_header header;
    std::string calibration_id;
    std::optional<RasterBuffer> pixels;
    std::optional<DepthDistanceModel> distance_model;
    std::optional<double> meters_per_unit;
    std::optional<double> invalid_raw_value;

    // Returns a distance in meters according to distance_model, when a usable pixel is available.
    [[nodiscard]] std::optional<double> DistanceMetersAt(std::size_t x, std::size_t y) const {
        if (header.validity != SampleValidity::Valid || !pixels || !distance_model || !meters_per_unit) {
            return std::nullopt;
        }
        if (!std::isfinite(*meters_per_unit) || *meters_per_unit <= 0.0) {
            throw std::invalid_argument("meters_per_unit must be finite and positive");
        }
        if (x >= pixels->width_px()) {
            throw std::out_of_range("depth column out of range");
        }
        const double raw = ReadDepthPixel(pixels->RowData(y), pixels->encoding(), x);
        if (!std::isfinite(raw) || raw < 0.0 || (invalid_raw_value && raw == *invalid_raw_value)) {
            return std::nullopt;
        }
        const double distance_m = raw * *meters_per_unit;
        return std::isfinite(distance_m) ? std::optional<double>{distance_m} : std::nullopt;
    }

private:
    static double ReadDepthPixel(const std::uint8_t* row, PixelEncoding encoding, std::size_t x) {
        if (encoding == PixelEncoding::Uint16LE) {
            const auto* pixel = row + 2 * x;
            return pixel[0] | (static_cast<std::uint16_t>(pixel[1]) << 8);
        }
        if (encoding == PixelEncoding::Float32LE) {
            const auto* pixel = row + 4 * x;
            const std::uint32_t bits = static_cast<std::uint32_t>(pixel[0])
                                     | (static_cast<std::uint32_t>(pixel[1]) << 8)
                                     | (static_cast<std::uint32_t>(pixel[2]) << 16)
                                     | (static_cast<std::uint32_t>(pixel[3]) << 24);
            static_assert(sizeof(float) == sizeof(bits) && std::numeric_limits<float>::is_iec559);
            float value;
            std::memcpy(&value, &bits, sizeof(value));
            return value;
        }
        throw std::invalid_argument("depth requires Uint16LE or Float32LE pixels");
    }
};

struct RangeSample {
    sample_header header;
    std::optional<double> distance_m;
    // Unit vector from the sensor origin along the measurement ray, in header.frame_id.
    std::optional<Eigen::Vector3d> direction;
    std::optional<double> min_range_m;
    std::optional<double> max_range_m;
    // Normalized source quality in [0, 1], if reported.
    std::optional<double> quality;
};


enum class OpticalFlowUnit { Pixels, Radians };

struct OpticalFlowSample {
    sample_header header;
    // Integrated displacement along the measurement axes of header.frame_id.
    std::optional<Eigen::Vector2d> displacement;
    std::optional<OpticalFlowUnit> unit;
    std::optional<std::chrono::nanoseconds> integration_time;
    // Normalized source quality in [0, 1], if reported.
    std::optional<double> quality;
};

}  // namespace airplan::core
