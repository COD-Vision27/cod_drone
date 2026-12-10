#include "replay_diagnostics.hpp"

#include <fstream>
#include <iomanip>
#include <locale>
#include <sstream>
#include <stdexcept>

namespace {

int ValidityCode(airplan::core::SampleValidity validity) {
    switch (validity) {
        case airplan::core::SampleValidity::Missing: return 0;
        case airplan::core::SampleValidity::Valid: return 1;
        case airplan::core::SampleValidity::Invalid: return 2;
    }
    throw std::invalid_argument("Unknown sample validity");
}

template <typename T>
void WriteOptional(std::ostringstream& out, const std::optional<T>& value) {
    if (value) {
        out << *value;
    }
}

void WriteOptionalMs(std::ostringstream& out, const std::optional<std::int64_t>& value_ns) {
    if (value_ns) {
        out << static_cast<double>(*value_ns) / 1e6;
    }
}

void WriteOptionalVec3(std::ostringstream& out, const std::optional<Eigen::Vector3d>& value) {
    if (value) {
        out << value->x() << ',' << value->y() << ',' << value->z();
    } else {
        out << ",,";
    }
}

}  // namespace

namespace airplan::replay {

DiagnosticRow MakeDiagnosticRow(std::int64_t now_mono_ns, const core::ExternalPose& pose, const core::ImuSample& imu,
                                const core::RangeSample& range, const core::ImageFrame& image) {
    DiagnosticRow row;
    row.now_mono_ns = now_mono_ns;

    row.pose_validity = pose.header.validity;
    if (!pose.header.source_id.empty()) {
        row.pose_sequence = pose.header.sequence;
    }
    row.pose_position_m = pose.position_m;
    row.pose_transport_latency_ns = pose.header.transport_latency_ns();
    row.pose_age_ns = pose.header.age_at_ns(now_mono_ns);

    row.imu_validity = imu.header.validity;
    if (!imu.header.source_id.empty()) {
        row.imu_sequence = imu.header.sequence;
    }
    row.imu_angular_velocity_rad_s = imu.angular_velocity_rad_s;

    row.range_validity = range.header.validity;
    if (!range.header.source_id.empty()) {
        row.range_sequence = range.header.sequence;
    }
    row.range_distance_m = range.distance_m;
    row.range_age_ns = range.header.age_at_ns(now_mono_ns);

    row.image_validity = image.header.validity;
    if (!image.header.source_id.empty()) {
        row.image_sequence = image.header.sequence;
    }
    if (image.pixels) {
        row.image_width_px = image.pixels->width_px();
        row.image_height_px = image.pixels->height_px();
    }
    return row;
}

std::string FormatDiagnosticsCsv(const std::vector<DiagnosticRow>& rows) {
    std::ostringstream csv;
    csv.imbue(std::locale::classic());
    csv << std::setprecision(15);
    csv << "time_s,"
        << "pose_sequence,pose_x_m,pose_y_m,pose_z_m,pose_transport_latency_ms,pose_age_ms,pose_validity,"
        << "imu_sequence,imu_wx_rad_s,imu_wy_rad_s,imu_wz_rad_s,imu_validity,"
        << "range_sequence,range_distance_m,range_age_ms,range_validity,"
        << "image_sequence,image_width_px,image_height_px,image_validity\n";

    for (const auto& row : rows) {
        csv << static_cast<double>(row.now_mono_ns) / 1e9 << ',';

        WriteOptional(csv, row.pose_sequence);
        csv << ',';
        WriteOptionalVec3(csv, row.pose_position_m);
        csv << ',';
        WriteOptionalMs(csv, row.pose_transport_latency_ns);
        csv << ',';
        WriteOptionalMs(csv, row.pose_age_ns);
        csv << ',' << ValidityCode(row.pose_validity) << ',';

        WriteOptional(csv, row.imu_sequence);
        csv << ',';
        WriteOptionalVec3(csv, row.imu_angular_velocity_rad_s);
        csv << ',' << ValidityCode(row.imu_validity) << ',';

        WriteOptional(csv, row.range_sequence);
        csv << ',';
        WriteOptional(csv, row.range_distance_m);
        csv << ',';
        WriteOptionalMs(csv, row.range_age_ns);
        csv << ',' << ValidityCode(row.range_validity) << ',';

        WriteOptional(csv, row.image_sequence);
        csv << ',';
        WriteOptional(csv, row.image_width_px);
        csv << ',';
        WriteOptional(csv, row.image_height_px);
        csv << ',' << ValidityCode(row.image_validity) << '\n';
    }
    return csv.str();
}

void SaveDiagnosticsCsv(const std::filesystem::path& path, const std::vector<DiagnosticRow>& rows) {
    if (path.has_parent_path() && !path.parent_path().empty()) {
        std::filesystem::create_directories(path.parent_path());
    }
    const auto csv = FormatDiagnosticsCsv(rows);
    std::ofstream output(path);
    output << csv;
    output.close();
    if (!output) {
        throw std::runtime_error("Cannot write diagnostics CSV '" + path.string() + "'");
    }
}

}  // namespace airplan::replay
