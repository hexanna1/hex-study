#include "search.h"

int main() {
  std::ios::sync_with_stdio(false);
  std::cout << std::setprecision(std::numeric_limits<double>::max_digits10);
  try {
    Search search;
    int starts, width, visible, budget;
    std::istringstream config(read_line());
    if (!(config >> search.size >> starts >> width >> visible >> budget))
      throw std::runtime_error("Missing opening search parameters");
    for (int i = 0; i < starts; ++i) {
      auto line = read_line();
      auto root = search.add(line.substr(0, line.find('\t')), 1);
      search.starts.emplace_back(root, std::stod(line.substr(line.find('\t') + 1)));
      root->evaluate(read_line());
    }
    while (int(search.nodes.size()) < budget) {
      int count = search.nodes.size();
      search.select_batch(std::min(width, budget - count));
      if (!search.evaluate_batch())
        break;
    }
    std::cout << '\n';
    search.publish(std::min(visible, int(search.nodes.size())));
  } catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
