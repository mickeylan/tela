#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <utility>

namespace tela::qwen35::detail {

class PrepackFeeder {
 public:
  using StageFn = std::function<void(int layer, std::byte* dst)>;

  PrepackFeeder(int layer_count, std::array<std::byte*, 2> host_slots, StageFn stage_fn,
                const std::atomic<bool>* cancel = nullptr)
      : layer_count_(layer_count),
        slots_(host_slots),
        stage_fn_(std::move(stage_fn)),
        cancel_(cancel) {
    if (layer_count_ < 0 || !slots_[0] || !slots_[1] || !stage_fn_) {
      throw std::invalid_argument("qwen35::PrepackFeeder: invalid constructor argument");
    }
    if (layer_count_ > 0) {
      worker_ = std::thread([this] { worker_loop(); });
    }
  }

  ~PrepackFeeder() noexcept { stop(); }

  PrepackFeeder(const PrepackFeeder&) = delete;
  PrepackFeeder& operator=(const PrepackFeeder&) = delete;

  std::byte* acquire_packed(int layer) {
    if (layer < 0 || layer >= layer_count_) {
      throw std::out_of_range("qwen35::PrepackFeeder::acquire_packed: layer out of range");
    }
    const std::size_t slot = static_cast<std::size_t>(layer & 1);
    std::unique_lock<std::mutex> lock(mu_);
    cv_cons_.wait(lock, [&] {
      return stop_ || (slot_state_[slot] == SlotState::ready && slot_layer_[slot] == layer) || error_ != nullptr;
    });
    if (stop_) throw std::runtime_error("qwen35::PrepackFeeder: stopped");
    if (slot_state_[slot] == SlotState::ready && slot_layer_[slot] == layer) return slots_[slot];
    if (error_ != nullptr) {
      std::exception_ptr err = error_;
      lock.unlock();
      std::rethrow_exception(err);
    }
    throw std::runtime_error("qwen35::PrepackFeeder: unexpected wake");
  }

  void release_host_slot(int slot) noexcept {
    const std::size_t s = static_cast<std::size_t>(slot & 1);
    bool released = false;
    {
      std::lock_guard<std::mutex> lock(mu_);
      if (slot_state_[s] == SlotState::ready) {
        slot_state_[s] = SlotState::free;
        slot_layer_[s] = -1;
        released = true;
      }
    }
    if (released) cv_prod_.notify_one();
  }

  void stop() noexcept {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stop_ = true;
    }
    cv_prod_.notify_all();
    cv_cons_.notify_all();
    if (worker_.joinable()) worker_.join();
  }

 private:
  enum class SlotState : std::uint8_t { free, packing, ready };

  bool is_cancelled() const noexcept { return cancel_ != nullptr && cancel_->load(std::memory_order_acquire); }

  void worker_loop() noexcept {
    for (;;) {
      int layer = -1;
      std::size_t slot = 0;
      std::byte* dst = nullptr;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_prod_.wait(lock, [&] {
          if (stop_ || error_ != nullptr || next_layer_ >= layer_count_) return true;
          return slot_state_[static_cast<std::size_t>(next_layer_ & 1)] == SlotState::free;
        });
        if (stop_ || error_ != nullptr || next_layer_ >= layer_count_) return;
        if (is_cancelled()) {
          error_ = std::make_exception_ptr(std::runtime_error("qwen35::encode: cancelled"));
          cv_cons_.notify_all();
          return;
        }
        layer = next_layer_;
        slot = static_cast<std::size_t>(layer & 1);
        slot_state_[slot] = SlotState::packing;
        dst = slots_[slot];
      }

      std::exception_ptr err;
      try {
        stage_fn_(layer, dst);
      } catch (...) {
        err = std::current_exception();
      }

      {
        std::lock_guard<std::mutex> lock(mu_);
        if (err) {
          error_ = std::move(err);
          slot_state_[slot] = SlotState::free;
          slot_layer_[slot] = -1;
          cv_cons_.notify_all();
          return;
        }
        slot_layer_[slot] = layer;
        slot_state_[slot] = SlotState::ready;
        ++next_layer_;
      }
      cv_cons_.notify_all();
    }
  }

  int layer_count_ = 0;
  std::array<std::byte*, 2> slots_{nullptr, nullptr};
  StageFn stage_fn_;
  const std::atomic<bool>* cancel_ = nullptr;

  std::mutex mu_;
  std::condition_variable cv_prod_;
  std::condition_variable cv_cons_;
  std::array<SlotState, 2> slot_state_{SlotState::free, SlotState::free};
  std::array<int, 2> slot_layer_{-1, -1};
  int next_layer_ = 0;
  bool stop_ = false;
  std::exception_ptr error_;
  std::thread worker_;
};

}  // namespace tela::qwen35::detail
