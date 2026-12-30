/*
** Copyright (c) 2026 LunarG, Inc.
**
** Permission is hereby granted, free of charge, to any person obtaining a
** copy of this software and associated documentation files (the "Software"),
** to deal in the Software without restriction, including without limitation
** the rights to use, copy, modify, merge, publish, distribute, sublicense,
** and/or sell copies of the Software, and to permit persons to whom the
** Software is furnished to do so, subject to the following conditions:
**
** The above copyright notice and this permission notice shall be included in
** all copies or substantial portions of the Software.
**
** THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
** IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
** FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
** AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
** LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
** FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
** DEALINGS IN THE SOFTWARE.
*/

#ifndef GFXRECON_DECODE_FILL_MEMORY_2_PATCH_H
#define GFXRECON_DECODE_FILL_MEMORY_2_PATCH_H

#include "decode/metadata_consumer_base.h"
#include "decode/vulkan_device_address_tracker.h"
#include "format/format.h"
#include "graphics/vulkan_shader_group_handle.h"
#include "util/defines.h"

#include <cstdint>
#include <functional>
#include <unordered_map>
#include <vector>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(decode)

/// @brief Maps values in a copy of the records of one FillMemoryCommand2 block.
class FillMemoryPatcher
{
  public:
    /// Maps one value in place.
    using MapValueFunction = std::function<void(uint8_t* value)>;

    /// Copies the record data.
    explicit FillMemoryPatcher(const std::vector<FillMemoryRecord>& records);

    // The records point into the copy.
    FillMemoryPatcher(const FillMemoryPatcher&)            = delete;
    FillMemoryPatcher& operator=(const FillMemoryPatcher&) = delete;

    /// @brief Maps each value of the range, of value_size bytes.
    ///
    /// A value may span records, but must lie fully inside them, otherwise it is skipped.
    /// @return false if a value was skipped.
    bool Patch(const format::ResourceValueRange& range, uint32_t value_size, const MapValueFunction& map_value);

    /// The records, with the patched data.
    const std::vector<FillMemoryRecord>& GetRecords() const { return records_; }

  private:
    bool PatchValue(uint64_t offset, uint32_t value_size, const MapValueFunction& map_value);

    std::vector<uint8_t>          storage_;
    std::vector<FillMemoryRecord> records_;
    uint64_t                      records_end_{ 0 }; ///< End of the record with the highest end offset.
};

// Size of a Vulkan resource value that MapVulkanResourceValue can map, or 0.
uint32_t GetVulkanResourceValueSize(format::ResourceValueType type);

// Maps a capture-time device address to its replay-time address. Leaves null and unknown addresses as they are.
void MapVulkanResourceValue(const VulkanDeviceAddressTracker& address_tracker,
                            format::ResourceValueType         type,
                            uint8_t*                          value);

// Maps a capture-time shader group handle with the capture to replay handles of its pipeline. Leaves unknown handles as
// they are, and also handles whose replay value the map would change again: the address replacer uses the same map
// later. Returns true if the handle was mapped.
bool MapVulkanShaderGroupHandle(
    const std::unordered_map<graphics::shader_group_handle_t, graphics::shader_group_handle_t>& handle_map,
    uint32_t                                                                                    handle_size,
    uint8_t*                                                                                    value);

GFXRECON_END_NAMESPACE(decode)
GFXRECON_END_NAMESPACE(gfxrecon)

#endif // GFXRECON_DECODE_FILL_MEMORY_2_PATCH_H
