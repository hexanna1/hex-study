#include "position_expand.h"

int main() {
  try {
    std::string line;
    std::getline(std::cin, line);
    int board_size = std::stoi(line);
    while (std::getline(std::cin, line)) {
      Position pos = parse_position(line);
      if (pos.size != board_size)
        throw std::runtime_error("board-size mismatch");
      RuleContext rules = rule_context(pos);
      std::string row;
      auto emit = [&](int id) {
        Point move{id / (pos.size + 1), id % (pos.size + 1)};
        if (!row.empty())
          row += ' ';
        row += cell(move);
        row += '=';
        if (normalize_move(move, pos, rules))
          row += cell(move);
      };
      for (int id : pos.occupied)
        emit(id);
      for (int id : rules.dead)
        emit(id);
      for (const auto &entry : rules.canonical_moves)
        emit(entry.first);
      std::cout << row << '\n';
    }
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
