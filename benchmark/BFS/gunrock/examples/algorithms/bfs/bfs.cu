#include <gunrock/algorithms/bfs.hxx>
#include <gunrock/util/performance.hxx>
#include <gunrock/io/parameters.hxx>
#include <gunrock/framework/benchmark.hxx>
#include <gunrock/util/utils.h>
#include <sys/time.h>
#include <unistd.h>
#include "bfs_cpu.hxx"  // Reference implementation
// #define POWER
using namespace gunrock;
using namespace memory;

void checkCuda(cudaError_t result,
               char const* const func,
               const char* const file,
               int const line) {
  if (result != cudaSuccess) {
    std::cerr << "CUDA error = " << static_cast<unsigned int>(result) << " at "
              << file << ":" << line << " '" << func << "' \n";
    std::cerr << "CUDA error message: " << cudaGetErrorString(result)
              << std::endl;
    cudaDeviceReset();
    exit(99);
  }
}
// Macro to simplify calling checkCuda with function name, file name, and line
// number
#define checkCudaErrors(val) checkCuda((val), #val, __FILE__, __LINE__)

void test_bfs(int num_arguments, char** argument_array) {
  // --
  // Define types

  using vertex_t = int;
  using edge_t = int;
  using weight_t = float;

  using csr_t =
      format::csr_t<memory_space_t::device, vertex_t, edge_t, weight_t>;

  using csc_t =
      format::csc_t<memory_space_t::device, vertex_t, edge_t, weight_t>;

  // --
  // IO

  gunrock::io::cli::parameters_t params(num_arguments, argument_array,
                                        "Breadth First Search");

  io::matrix_market_t<vertex_t, edge_t, weight_t> mm;
  auto [properties, coo] = mm.load(params.filename);

  // define to process directed or undirected graphs

  // bool is_directed = true;
  csr_t csr;

  // auto properties = csr.read_matrix_from_binary_file(params.filename,
  // is_directed);

  if (params.binary) {
    csr.read_binary(params.filename);
  } else {
    csr.from_coo(coo);
  }

  // --
  // Build graph

  auto G = graph::build<memory_space_t::device>(properties, csr);

  // --
  // Params and memory allocation

  size_t n_vertices = G.get_number_of_vertices();
  size_t n_edges = G.get_number_of_edges();
  thrust::device_vector<vertex_t> distances(n_vertices);
  thrust::device_vector<vertex_t> predecessors(n_vertices);

  // Parse sources
  std::vector<int> source_vect;
  gunrock::io::cli::parse_source_string(params.source_string, &source_vect,
                                        n_vertices, params.num_runs,
                                        params.filename);

  // std::cout<<params.num_runs<<std::endl;

  // Parse tags
  std::vector<std::string> tag_vect;
  gunrock::io::cli::parse_tag_string(params.tag_string, &tag_vect);

  // --
  // Run problem

  size_t n_runs = source_vect.size();
  // printf("n_runs = %d\n", n_runs);
  std::vector<float> run_times;
  int64_t iteration = 0;
  int warmuptime = 5;
  // Warmup
#ifdef POWER
  warmuptime = 0;
#endif
  for (int i = 0; i < warmuptime; i++) {
    benchmark::INIT_BENCH();

    run_times.push_back(
        gunrock::bfs::run(G, source_vect[i], distances.data().get(),
                          predecessors.data().get(), &iteration, 0));

    benchmark::host_benchmark_t metrics = benchmark::EXTRACT();

    benchmark::DESTROY_BENCH();
  }

  auto benchmark_metrics = std::vector<benchmark::host_benchmark_t>(n_runs);

  for (int i = 0; i < n_runs; i++) {
    benchmark::INIT_BENCH();
    // std::cout << "source = " << source_vect[i] << std::endl;
    run_times.push_back(
        gunrock::bfs::run(G, source_vect[i], distances.data().get(),
                          predecessors.data().get(), &iteration, 1));
    // std::cout<<"iteration = "<<iteration<<" , runtime =
    // "<<run_times[i]<<std::endl;

    benchmark::host_benchmark_t metrics = benchmark::EXTRACT();
    benchmark_metrics[i] = metrics;

    benchmark::DESTROY_BENCH();
  }

  // Export metrics
  if (params.export_metrics) {
    gunrock::util::stats::export_performance_stats(
        benchmark_metrics, n_edges, n_vertices, run_times, "bfs",
        params.filename, "market", params.json_dir, params.json_file,
        source_vect, tag_vect, num_arguments, argument_array);
  }

  float avg_run_time =
      std::accumulate(run_times.begin(), run_times.end(), 0.0) /
      run_times.size();

  // Print info for last run
  std::cout << "Source : " << source_vect.back() << "\n";
  print::head(distances, 40, "GPU distances");
  std::cout << "GPU Elapsed Time : " << avg_run_time << " (ms)" << std::endl;
  std::cout << "GPU iterations = " << iteration << std::endl;

  // Assuming 'params.filename' is a std::string and 'algorithm_version' is
  // available and valid
  std::string filename =
      params.filename;  // If params.filename is already a std::string

  const char* last_slash = strrchr(filename.c_str(), '/');
  // Find the second last slash
  const char* second_last_slash = last_slash - 1;
  while (second_last_slash > filename.c_str() && *second_last_slash != '/') {
    second_last_slash--;
  }
  // Find the third last slash
  const char* third_last_slash = second_last_slash - 1;
  while (third_last_slash > filename.c_str() && *third_last_slash != '/') {
    third_last_slash--;
  }
  third_last_slash++;  // Move to the start of the group name
  // Extract the group name as a substring
  size_t group_length = second_last_slash - third_last_slash;
  std::string group(third_last_slash, group_length);
  // Extract the name as a substring
  size_t name_length = last_slash - second_last_slash - 1;
  std::string name(second_last_slash + 1, name_length);

  // Find the start and end of the group in the filename

  // std::string group;
  // std::string name;
  // const char* group_end = strrchr(filename.c_str(), '/');
  // if (!group_end) {
  //   group = "";       // No group found
  //   name = filename;  // Entire filename is the name
  // } else {
  //   const char* group_start = group_end - 1;
  //   while (group_start > filename.c_str() && *group_start != '/') {
  //     group_start--;
  //   }
  //   group_start++;

  //   size_t group_length = group_end - group_start;
  //   group = std::string(group_start, group_length);

  //   // Find the start and end of the name in the filename
  //   const char* name_start = group_end + 1;
  //   const char* name_end = strrchr(name_start, '.');
  //   if (!name_end) {
  //     name_end = filename.c_str() + filename.length();  // No extension found
  //   }

  //   size_t name_length = name_end - name_start;
  //   name = std::string(name_start, name_length);
  // }

  // std::cout << "Group: " << group << "\n";
  // std::cout << "Name: " << name << "\n";
  std::string alg_filename = "./data/perf_bfs.csv";

  // Make sure alg_filename is a std::string
  std::ofstream file(alg_filename,
                     std::ios::app);  // Open the file for appending
  if (file.is_open()) {
    file << group << "," << name << "," << csr.number_of_rows << ","
         << csr.number_of_columns << "," << csr.number_of_nonzeros << ","
         << "baseline," << avg_run_time << ",0,0";
    file << "\n";

    file.close();  // Close the file
  } else {
    std::cerr << "Unable to open file for writing: " << alg_filename
              << std::endl;
  }

  // --
  // CPU Run

  if (params.validate) {
    thrust::host_vector<vertex_t> h_distances(n_vertices);
    thrust::host_vector<vertex_t> h_predecessors(n_vertices);

    // Validate with last source in source vector
    float cpu_elapsed = bfs_cpu::run<csr_t, vertex_t, edge_t>(
        csr, source_vect.back(), h_distances.data(), h_predecessors.data());

    int n_errors =
        util::compare(distances.data().get(), h_distances.data(), n_vertices);
    print::head(h_distances, 40, "CPU Distances");

    std::cout << "CPU Elapsed Time : " << cpu_elapsed << " (ms)" << std::endl;
    std::cout << "Number of errors : " << n_errors << std::endl;
  }
}

int main(int argc, char** argv) {
  test_bfs(argc, argv);
}
