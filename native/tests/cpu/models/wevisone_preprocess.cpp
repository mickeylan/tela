#include "common/test_support.h"
#include "models/wevisone/preprocess.h"

#include <cstdint>
#include <vector>

namespace {

using namespace tela;
using check::require;

std::vector<std::uint8_t> pattern_image(int H, int W) {
  std::vector<std::uint8_t> img(std::size_t(H) * W * 3);
  for (int y = 0; y < H; ++y)
    for (int x = 0; x < W; ++x) {
      img[(std::size_t(y) * W + x) * 3 + 0] = std::uint8_t((x * 53 + y * 17 + 7) % 256);
      img[(std::size_t(y) * W + x) * 3 + 1] = std::uint8_t((x * 11 + y * 71 + 3) % 256);
      img[(std::size_t(y) * W + x) * 3 + 2] = std::uint8_t((x * 97 + y * 29 + 101) % 256);
    }
  return img;
}

void test_smart_resize() {
  using namespace models::wevisone;
  const std::pair<int, int> cases[] = {
      {480, 640}, {100, 100}, {37, 53}, {1080, 1920}, {1, 1}, {3000, 4000}, {2048, 2048}, {33, 33}, {4000, 800},
  };
  const std::pair<int, int> expected[] = {
      {480, 640}, {128, 128}, {128, 160}, {1056, 1920}, {128, 128}, {1216, 1632}, {1440, 1440}, {128, 128}, {3200, 640},
  };
  for (std::size_t i = 0; i < std::size(expected); ++i) {
    const auto got = smart_resize_grid(cases[i].first, cases[i].second);
    require(got == expected[i], "smart_resize case " + std::to_string(i));
  }
}

void test_resize_u8() {
  using namespace models::wevisone;
  const auto img = pattern_image(5, 7);
  // Reference values from torch F.interpolate(uint8, bicubic, antialias=True).
  const std::vector<std::uint8_t> ref4x3 = {
      48,  21,  137, 164, 46,  127, 78,  71,  140, 69,  107, 130, 189, 137, 97,  102, 173, 135,
      96,  212, 92,  164, 184, 135, 88,  86,  109, 120, 80,  134, 154, 85,  174, 85,  64,  101};
  const auto out = resize_bicubic_u8(img.data(), 5, 7, 4, 3);
  require(out.size() == 4 * 3 * 3, "resize size");
  int mismatches = 0;
  for (std::size_t i = 0; i < out.size(); ++i)
    if (out[i] != ref4x3[i]) ++mismatches;
  require(mismatches == 0, "resize 4x3 mismatches=" + std::to_string(mismatches));

  const auto out1 = resize_bicubic_u8(img.data(), 5, 7, 1, 1);
  require(out1.size() == 3, "resize 1x1 size");
  const std::uint8_t ref1x1[3] = {119, 113, 126};
  for (int i = 0; i < 3; ++i) require(out1[i] == ref1x1[i], "resize 1x1");

  const auto f = resize_8bit_rgb(img.data(), 5, 7, 4, 3);
  require(f.size() == 36, "float size");
  for (std::size_t i = 0; i < 18; ++i) require(f[i] == float(ref4x3[i]) / 255.0f, "float values");

  const auto same = resize_bicubic_u8(img.data(), 5, 7, 5, 7);
  require(same == img, "identity resize");
}

}  // namespace

int main() {
  return check::run("wevisone_preprocess", [] {
    test_smart_resize();
    test_resize_u8();
  });
}
