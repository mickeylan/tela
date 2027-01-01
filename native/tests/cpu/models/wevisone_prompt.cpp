#include "common/test_support.h"
#include "models/wevisone/prompt.h"

#include <cmath>
#include <string>
#include <vector>

namespace {

using namespace tela;
using check::require;

void test_added_tokens() {
  const auto toks = models::wevisone::added_tokens();
  require(toks.size() == 1010, "added token count");
  require(toks[0].first == "<0>" && toks[0].second == 151669, "first added token id");
  require(toks[1000].first == "<1000>" && toks[1000].second == 152669, "1000th added token id");
  require(toks[1009].first == "<OBJ>" && toks[1009].second == 152678, "OBJ token id");
  require(models::wevisone::k_vocab_size == 152680, "vocab size");
}

void test_build_prompt() {
  using namespace models::wevisone;
  const std::vector<RefBox> boxes = {{12.0f, 34.0f, 56.0f, 78.0f}, {100.0f, 200.0f, 300.0f, 400.0f}};
  const std::string q_single = "a person wearing a hat";
  const std::string q_lines = " cat \n\ndog  ";
  require(build_prompt("segmentation", q_single, boxes, 640, 480) ==
              "Locate the instances that match the following description and provide the alpha mattes: a person wearing a hat.",
          "segmentation prompt");
  require(build_prompt("detection", q_lines, boxes, 640, 480) ==
              "Locate all the instances that match the following description: cat. dog.",
          "detection prompt");
  require(build_prompt("referring", q_single, boxes, 640, 480) ==
              "Locate the instances that match the following description: a person wearing a hat.",
          "referring prompt");
  require(build_prompt("point", q_lines, boxes, 640, 480) == "point to: cat. dog", "point prompt");
  require(build_prompt("count_box", q_single, boxes, 640, 480) ==
              "How many a person wearing a hat in the image? Please count them with boxes.",
          "count_box prompt");
  require(build_prompt("count_point", q_single, boxes, 640, 480) ==
              "How many a person wearing a hat in the image?", "count_point prompt");
  require(build_prompt("ocr", q_single, boxes, 640, 480) == "detect all the word in the box format", "ocr prompt");
  require(build_prompt("ocr_grounding", q_single, boxes, 640, 480) ==
              "Locate the following text in the image: a person wearing a hat", "ocr_grounding prompt");
  require(build_prompt("visual_prompt", q_single, boxes, 640, 480) ==
              "Locate all similar objects in the image based on the reference boxes: <ref>object 1</ref><box>"
              "<18><70><106><233>,<156><416><625><1000></box>",
          "visual_prompt prompt");
  require(build_prompt("freeform", "  raw query  ", boxes, 640, 480) == "raw query", "freeform prompt");
  require(build_prompt("segmentation", "what?", {}, 640, 480) ==
              "Locate the instances that match the following description and provide the alpha mattes: what?",
          "punctuated phrase");
  require(template_text("hi") ==
              "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
          "template");
  for (const char* t : {"segmentation", "detection", "referring", "point", "count_box", "count_point", "ocr",
                        "ocr_grounding", "visual_prompt", "freeform"})
    require(valid_task(t), std::string("valid task ") + t);
  require(!valid_task("bogus"), "invalid task rejected");
}

void test_parse_shapes() {
  using namespace models::wevisone;
  {
    const auto r = parse_shapes("<ref>cat</ref><box><100><200><500><600><OBJ></box>", 640, 480);
    require(r.boxes.size() == 1 && r.boxes[0].label == "cat", "box label");
    require(std::fabs(r.boxes[0].x - 64.0f) < 1e-4f && std::fabs(r.boxes[0].y - 96.0f) < 1e-4f &&
                std::fabs(r.boxes[0].width - 256.0f) < 1e-4f && std::fabs(r.boxes[0].height - 192.0f) < 1e-4f,
            "box pixels");
    require(r.objects.size() == 1 && r.objects.at(0).ordinal == 0, "object pairing");
    require(std::fabs(r.objects.at(0).x2 - 0.5f) < 1e-6f && std::fabs(r.objects.at(0).y2 - 0.6f) < 1e-6f,
            "object normalized box");
  }
  {
    const auto r = parse_shapes("<ref> a </ref> <box><0><1000><500><700></box>", 640, 480);
    require(r.boxes.empty(), "inverted box filtered");
  }
  {
    const auto r = parse_shapes("<ref>dot</ref><point><333><667><334><668></point>", 641, 481);
    require(r.points.size() == 2 && r.points[0].x == 213 && r.points[0].y == 321, "point banker rounding");
    require(r.points[1].x == 214 && r.points[1].y == 321, "point second");
  }
  {
    const auto r = parse_shapes("<ref>multi</ref><box><100><100><200><200>,<300><300><400><400></box>", 1000, 1000);
    require(r.boxes.size() == 2 && r.boxes[1].x == 300.0f && r.boxes[1].width == 100.0f, "comma multiple boxes");
  }
  {
    const auto r =
        parse_shapes("<ref>x</ref><polygon><1><2><3><4></polygon><ref>y</ref><box><10><10><500><500><OBJ></box>", 100, 100);
    require(r.boxes.size() == 1 && r.boxes[0].label == "y", "polygon ignored");
    require(r.objects.size() == 1 && r.objects.at(0).ordinal == 0, "polygon box pairing");
  }
  {
    const auto r =
        parse_shapes("<ref></ref><box><10><20><30><40><OBJ><50><60><70><80><OBJ></box>", 1000, 1000);
    require(r.boxes.size() == 2 && r.boxes[0].label == "object", "default label");
    require(r.objects.size() == 2 && r.objects.at(1).ordinal == 1, "second OBJ pairing");
  }
  {
    const auto r = parse_shapes("no shapes", 100, 100);
    require(r.boxes.empty() && r.points.empty() && r.objects.empty(), "no shapes");
  }
  {
    const auto r = parse_shapes("<ref>z</ref><box><100><100><200><200><OBJ><box><300><300><400><400></box>", 100, 100);
    require(r.boxes.size() == 2 && r.boxes[0].label == "z" && r.boxes[1].label == "z", "nested box tag");
    require(r.objects.size() == 1, "nested box pairing");
  }
  {
    const auto r = parse_shapes("<ref>w</ref>\n<point><1><2><OBJ><3><4></point>", 1000, 1000);
    require(r.points.size() == 2 && r.points[0].x == 1 && r.points[0].y == 2, "newline point");
  }
  {
    const auto r = parse_shapes(
        "<ref>a</ref><box><10><10><20><20></box> trailing <ref>b</ref><point><600><400></point>", 1000, 1000);
    require(r.boxes.size() == 1 && r.points.size() == 1 && r.points[0].label == "b", "trailing text shape");
  }
}

}  // namespace

int main() {
  return check::run("wevisone_prompt", [] {
    test_added_tokens();
    test_build_prompt();
    test_parse_shapes();
  });
}
