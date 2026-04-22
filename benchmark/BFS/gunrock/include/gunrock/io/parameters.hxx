#include <cxxopts.hpp>

namespace gunrock {
namespace io {
namespace cli {

struct parameters_t {
  std::string filename;
  std::string source_string = "";
  std::string json_dir = ".";
  std::string json_file = "";
  std::string tag_string = "";
  int num_runs = 1;
  cxxopts::Options options;
  bool export_metrics = false;
  bool validate = false;
  bool binary = false;

  /**
   * @brief Construct a new parameters object and parse command line arguments.
   *
   * @param argc Number of command line arguments.
   * @param argv Command line arguments.
   */
  parameters_t(int argc, char** argv, std::string algorithm)
      : options(argv[0], algorithm + " example") {
    // Add command line options
    options.add_options()("help", "Print help")  // help
        ("export_metrics",
         "export performance analysis metrics")  // performance evaluation
        ("m,market", "Matrix file", cxxopts::value<std::string>())  // mtx file
        ("d,json_dir", "JSON output directory",
         cxxopts::value<std::string>())  // json output directory
        ("f,json_file", "JSON output file",
         cxxopts::value<std::string>())  // json output file
        ("t,tag", "Tags for the JSON output; comma-separated string of tags",
         cxxopts::value<std::string>());  // tags

    // Algorithms with sources
    if (algorithm == "Betweenness Centrality" ||
        algorithm == "Breadth First Search" ||
        algorithm == "Single Source Shortest Path") {
      options.add_options()("s,src",
                            "Source(s) (random if omitted); "
                            "comma-separated string of ints",
                            cxxopts::value<std::string>())  // source
          ("n,num_runs", "Number of runs (ignored if multiple sources passed)",
           cxxopts::value<int>());  // runs
      if (algorithm == "Breadth First Search" ||
          algorithm == "Single Source Shortest Path") {
        options.add_options()("validate", "CPU validation");  // validate
      }
    } else {
      options.add_options()("n,num_runs", "Number of runs",
                            cxxopts::value<int>());  // runs
    }

    // Parse command line arguments
    auto result = options.parse(argc, argv);

    if (result.count("help") || (result.count("market") == 0)) {
      std::cout << options.help({""}) << std::endl;
      std::exit(0);
    }

    if (result.count("market") == 1) {
      filename = result["market"].as<std::string>();
      if (util::is_binary_csr(filename)) {
        binary = true;
      } else if (!util::is_market(filename)) {
        std::cout << options.help({""}) << std::endl;
        std::exit(0);
      }
    } else {
      std::cout << options.help({""}) << std::endl;
      std::exit(0);
    }

    if (result.count("validate") == 1) {
      validate = true;
    }

    if (result.count("export_metrics") == 1) {
      export_metrics = true;
    }

    if (result.count("num_runs") == 1) {
      num_runs = result["num_runs"].as<int>();
    }

    if (result.count("tag") == 1) {
      tag_string = result["tag"].as<std::string>();
    }

    if (result.count("src") == 1) {
      source_string = result["src"].as<std::string>();
    }

    if (result.count("json_dir") == 1) {
      json_dir = result["json_dir"].as<std::string>();
    }

    if (result.count("json_file") == 1) {
      json_file = result["json_file"].as<std::string>();
    }
  }
};

void read_start_vertices(const std::string& file_path,
                         std::vector<int>* start_vertices,
                         int n_runs) {
  std::ifstream file(file_path);
  if (!file.is_open()) {
    std::cerr << "Could not open file " << file_path << std::endl;
    exit(1);
  }

  int value;
  while (file >> value &&
         start_vertices->size() < static_cast<size_t>(n_runs)) {
    start_vertices->push_back(value);
  }

  if (start_vertices->size() < static_cast<size_t>(n_runs)) {
    std::cerr << "File " << file_path << " contains fewer than " << n_runs
              << " vertices" << std::endl;
    exit(1);
  }

  file.close();
}

void parse_source_string(std::string source_str,
                         std::vector<int>* source_vect,
                         int n_vertices,
                         int n_runs,
                         std::string filename) {
  if (source_str == "") {
    // Generate random starting source (not implemented here)
    // std::random_device seed;
    // std::mt19937 engine(seed());
    // for (int i = 0; i < n_runs; i++) {
    //   std::uniform_int_distribution<int> dist(0, n_vertices - 1);
    //   source_vect->push_back(dist(engine));
    // }

    // Extract group and name from filename
    const char* last_slash = strrchr(filename.c_str(), '/');
    const char* second_last_slash = last_slash - 1;

    // Find the second last slash
    while (second_last_slash > filename.c_str() && *second_last_slash != '/') {
      second_last_slash--;
    }

    // Find the third last slash
    const char* third_last_slash = second_last_slash - 1;
    while (third_last_slash > filename.c_str() && *third_last_slash != '/') {
      third_last_slash--;
    }

    third_last_slash++;  // Move to the start of the group name

    // Calculate the length of the group name
    size_t group_length = second_last_slash - third_last_slash;
    std::string group(third_last_slash, group_length);

    // Extract name (file name without extension)
    size_t name_length = strrchr(filename.c_str(), '.') - (last_slash + 1);
    std::string name(last_slash + 1, name_length);

    // Construct the file path for start vertices
    std::string vertex_file_path =
        "./source_vertex/" +
        group + "/" + name + ".txt";

    std::cout<< group << "," << name << std::endl;

    // Allocate memory for start_vertex based on num_iterations
    read_start_vertices(vertex_file_path, source_vect, n_runs);

  } else {
    // If source_str is not empty, parse it as comma-separated vertex indices
    std::stringstream ss(source_str);
    while (ss.good()) {
      std::string source;
      getline(ss, source, ',');
      int source_int;
      try {
        source_int = std::stoi(source);
      } catch (...) {
        std::cout << "Error: Invalid source" << "\n";
        exit(1);
      }
      if (source_int >= 0 && source_int < n_vertices) {
        source_vect->push_back(source_int);
      } else {
        std::cout << "Error: Invalid source" << "\n";
        exit(1);
      }
    }

    // If only one source vertex is provided, replicate it for n_runs
    if (source_vect->size() == 1) {
      source_vect->insert(source_vect->end(), n_runs - 1, source_vect->at(0));
    }
  }
}

void parse_tag_string(std::string tag_str, std::vector<std::string>* tag_vect) {
  std::stringstream ss(tag_str);
  while (ss.good()) {
    std::string tag;
    getline(ss, tag, ',');
    if (tag != "") {
      tag_vect->push_back(tag);
    }
  }
}

}  // namespace cli
}  // namespace io
}  // namespace gunrock