#ifdef _WIN32
#include <gunrock/util/sysinfo.hxx>
#else
#include <sys/utsname.h>
#endif

#include <time.h>
#include <regex>
#include <filesystem>
#include <fstream>
#include <gunrock/cuda/device_properties.hxx>
#include <gunrock/util/compiler.hxx>
#include <gunrock/io/git.hxx>

namespace gunrock {
namespace util {
namespace stats {

using vertex_t = int;
using edge_t = int;

// Date version was last updated
std::string schema_version = "2022-10-28";

class system_info_t {
 private:
  struct utsname uts;

 public:
  system_info_t() { uname(&uts); }

  std::string sysname() const { return std::string(uts.sysname); }
  std::string release() const { return std::string(uts.release); }
  std::string version() const { return std::string(uts.version); }
  std::string machine() const { return std::string(uts.machine); }
  std::string nodename() const { return std::string(uts.nodename); }

  void get_sys_info(std::ofstream& out_file) {
    out_file << "sysinfo: {\n";
    out_file << "  sysname: " << sysname() << "\n";
    out_file << "  release: " << release() << "\n";
    out_file << "  version: " << version() << "\n";
    out_file << "  machine: " << machine() << "\n";
    out_file << "  nodename: " << nodename() << "\n";
    out_file << "}\n";
  }
};

void get_gpu_info(std::ofstream& out_file) {
  gunrock::gcuda::device_properties_t device_properties;

  // If no valid devices
  if (gunrock::gcuda::properties::device_count() == 0) {
    return;
  }

  gunrock::gcuda::properties::set_device_properties(&device_properties);
  out_file << "gpuinfo: {\n";
  out_file << "  name: "
           << gunrock::gcuda::properties::gpu_name(device_properties) << "\n";
  out_file << "  total_global_mem: "
           << gunrock::gcuda::properties::total_global_memory(device_properties)
           << "\n";
  out_file << "  major: "
           << gunrock::gcuda::properties::sm_major(device_properties) << "\n";
  out_file << "  minor: "
           << gunrock::gcuda::properties::sm_minor(device_properties) << "\n";
  out_file << "  clock_rate: "
           << gunrock::gcuda::properties::clock_rate(device_properties) << "\n";
  out_file << "  multi_processor_count: "
           << gunrock::gcuda::properties::multi_processor_count(
                  device_properties)
           << "\n";
  out_file << "  driver_version: "
           << gunrock::gcuda::properties::driver_version() << "\n";
  out_file << "  runtime_version: "
           << gunrock::gcuda::properties::runtime_version() << "\n";
  out_file << "  compute_version: "
           << gunrock::gcuda::properties::compute_version(device_properties)
           << "\n";
  out_file << "}\n";
}

void export_performance_stats(
    std::vector<benchmark::host_benchmark_t>& benchmark_metrics,
    size_t edges,
    size_t vertices,
    std::vector<float>& run_times,
    std::string primitive,
    std::string filename,
    std::string graph_type,
    std::string json_dir,
    std::string json_file,
    std::vector<int>& sources,
    std::vector<std::string>& tags,
    int argc,
    char** argv) {
  float avg_run_time, stdev_run_times, min_run_time, max_run_time;
  std::string time_s, time_ms, command_line_call;
  std::ofstream out_file;

  // Calculate stats
  if (run_times.size() == 1) {
    avg_run_time = run_times[0];
    stdev_run_times = 0;
    min_run_time = avg_run_time;
    max_run_time = avg_run_time;
  } else {
    avg_run_time = std::accumulate(run_times.begin(), run_times.end(), 0.0) /
                   run_times.size();
    std::vector<double> diff(run_times.size());
    std::transform(run_times.begin(), run_times.end(), diff.begin(),
                   [avg_run_time](double x) { return x - avg_run_time; });
    double sq_sum =
        std::inner_product(diff.begin(), diff.end(), diff.begin(), 0.0);
    stdev_run_times = std::sqrt(sq_sum / run_times.size());
    min_run_time = *std::min_element(run_times.begin(), run_times.end());
    max_run_time = *std::max_element(run_times.begin(), run_times.end());
  }

  // Get time info
  time_t rawtime;
  struct tm* timeinfo;
  char buffer[80];
  time(&rawtime);
  timeinfo = localtime(&rawtime);
  strftime(buffer, sizeof(buffer), "%a %b %d %H:%M:%S %Y", timeinfo);
  time_s = buffer;

  auto now = std::chrono::system_clock::now();
  auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                now.time_since_epoch()) %
            1000;
  time_ms = std::to_string(ms.count());

  // Get command line call
  for (int i = 0; i < argc; i++) {
    command_line_call += argv[i];
    command_line_call += " ";
  }
  command_line_call = command_line_call.substr(0, command_line_call.size() - 1);

  // Open output file for saving stats
  std::string json_dir_file;
  if (json_file == "") {
    std::string time_str_filename = time_s.substr(0, time_s.size() - 4) +
                                    time_ms + '_' +
                                    time_s.substr(time_s.length() - 4);
    std::string fn =
        std::filesystem::path(filename).filename().generic_string();
    int last = fn.find_last_of(".");
    fn = fn.substr(0, last);
    json_dir_file = json_dir + "/" + primitive + "_" + fn + "_" +
                    time_str_filename + ".txt";
  } else {
    json_dir_file = json_dir + "/" + json_file;
  }

  out_file.open(json_dir_file);
  if (out_file.is_open()) {
    out_file << "engine: Essentials\n";
    out_file << "primitive: " << primitive << "\n";
    out_file << "graph_type: " << graph_type << "\n";
    out_file << "num_edges: " << edges << "\n";
    out_file << "num_vertices: " << vertices << "\n";
    out_file << "srcs: " << sources.size()
             << "\n";  // Just outputting the size for simplicity
    out_file << "tags: " << tags.size()
             << "\n";  // Just outputting the size for simplicity
    out_file << "process_times: [";
    for (const auto& rt : run_times) {
      out_file << rt << ",";
    }
    out_file.seekp(-1, std::ios_base::end);  // Remove last comma
    out_file << "]\n";
    out_file << "avg_process_time: " << avg_run_time << "\n";
    out_file << "stddev_process_time: " << stdev_run_times << "\n";
    out_file << "min_process_time: " << min_run_time << "\n";
    out_file << "max_process_time: " << max_run_time << "\n";
    out_file << "time: " << time_s << "\n";
    out_file << "command_line: " << command_line_call << "\n";
    out_file << "git_commit_sha: " << gunrock::io::git_commit_sha1() << "\n";
    out_file << "schema: " << schema_version << "\n";
    out_file << "compiler: " << gunrock::util::stats::compiler << "\n";
    out_file << "compiler_version: " << gunrock::util::stats::compiler_version
             << "\n";
  } else {
    std::cerr << "Unable to open file for writing: " << json_dir_file
              << std::endl;
  }

  // Get GPU info and System info
  get_gpu_info(out_file);
  system_info_t sys;
  sys.get_sys_info(out_file);

  out_file.close();
}

}  // namespace stats
}  // namespace util
}  // namespace gunrock
