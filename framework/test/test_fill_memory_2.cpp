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

/// @file FillMemoryCommand2 meta-data block, parse -> decode round trip.

#include <catch2/catch.hpp>

#include "decode/block_buffer.h"
#include "decode/block_parser.h"
#include "decode/fill_memory_2_patch.h"
#include "decode/vulkan_device_address_tracker.h"
#include "decode/vulkan_mapped_group_handles.h"
#include "decode/vulkan_object_info_table.h"
#include "format/format.h"
#include "format/format_util.h"
#include "generated/generated_vulkan_consumer.h"
#include "generated/generated_vulkan_decoder.h"
#include "graphics/vulkan_shader_group_handle.h"
#include "util/compressor.h"

#include <algorithm>
#include <cstring>
#include <memory>
#include <unordered_map>
#include <vector>

namespace
{

using namespace gfxrecon;

// Records every ProcessFillMemoryCommand call. It does not override ProcessFillMemoryCommand2, so the
// default per-record split is what the test sees.
class FillMemoryRecorder : public decode::VulkanConsumer
{
  public:
    struct Fill
    {
        uint64_t             memory_id;
        uint64_t             offset;
        std::vector<uint8_t> data;
    };

    void ProcessFillMemoryCommand(uint64_t memory_id, uint64_t offset, uint64_t size, const uint8_t* data) override
    {
        fills.push_back({ memory_id, offset, std::vector<uint8_t>(data, data + size) });
    }

    std::vector<Fill> fills;
};

// Keeps what ProcessFillMemoryCommand2 receives, and lets the default split run too.
class FillMemory2Recorder : public FillMemoryRecorder
{
  public:
    void ProcessFillMemoryCommand2(uint64_t                                     memory_id,
                                   const decode::FillMemoryModifiers&           modifiers,
                                   const std::vector<decode::FillMemoryRecord>& records) override
    {
        received_modifiers.push_back(modifiers);
        FillMemoryRecorder::ProcessFillMemoryCommand2(memory_id, modifiers, records);
    }

    std::vector<decode::FillMemoryModifiers> received_modifiers;
};

struct TestRecord
{
    uint64_t             offset;
    std::vector<uint8_t> data;
};

struct TestModifier
{
    uint32_t             modifier_id;
    std::vector<uint8_t> data;
};

template <typename T>
void Append(std::vector<uint8_t>* bytes, const T& value)
{
    const auto* first = reinterpret_cast<const uint8_t*>(&value);
    bytes->insert(bytes->end(), first, first + sizeof(T));
}

format::ResourceValueRange MakeRange(
    format::ResourceValueType type, uint64_t offset, uint32_t count = 1, uint32_t stride = 0, uint64_t context_id = 0)
{
    return { offset, context_id, count, stride, static_cast<uint32_t>(type) };
}

TestModifier MakeResourceValuesModifier(const std::vector<format::ResourceValueRange>& ranges)
{
    TestModifier modifier{ static_cast<uint32_t>(format::FillMemoryModifierId::kResourceValues), {} };
    for (const format::ResourceValueRange& range : ranges)
    {
        Append(&modifier.data, range);
    }
    return modifier;
}

// Data that compresses well but differs per record and per byte position.
std::vector<uint8_t> MakeData(size_t size, uint8_t seed)
{
    std::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; ++i)
    {
        data[i] = static_cast<uint8_t>(seed + (i % 7));
    }
    return data;
}

std::vector<uint8_t> WriteFillMemory2Block(format::HandleId                 memory_id,
                                           const std::vector<TestModifier>& modifiers,
                                           const std::vector<TestRecord>&   records,
                                           const util::Compressor*          compressor)
{
    std::vector<uint8_t> payload;
    for (const TestModifier& modifier : modifiers)
    {
        Append(&payload, format::FillMemoryModifierHeader{ modifier.modifier_id, modifier.data.size() });
        payload.insert(payload.end(), modifier.data.begin(), modifier.data.end());
    }
    for (const TestRecord& record : records)
    {
        Append(&payload, format::FillMemoryRecordHeader{ record.offset, record.data.size() });
        payload.insert(payload.end(), record.data.begin(), record.data.end());
    }

    std::vector<uint8_t> body = payload;
    format::BlockType    type = format::BlockType::kMetaDataBlock;
    if (compressor != nullptr)
    {
        std::vector<uint8_t> compressed;
        const size_t         compressed_size = compressor->Compress(payload.size(), payload.data(), &compressed, 0);
        REQUIRE(compressed_size > 0);
        REQUIRE(compressed_size < payload.size());
        compressed.resize(compressed_size);
        body = compressed;
        type = format::BlockType::kCompressedMetaDataBlock;
    }

    format::FillMemoryCommand2Header header{};
    header.meta_header.block_header.type = type;
    header.meta_header.block_header.size = sizeof(header) - sizeof(format::BlockHeader) + body.size();
    header.meta_header.meta_data_id =
        format::MakeMetaDataId(format::ApiFamily_Vulkan, format::MetaDataType::kFillMemoryCommand2);
    header.thread_id      = 3;
    header.memory_id      = memory_id;
    header.layout_version = format::kFillMemoryCommand2LayoutVersion;
    header.modifier_count = static_cast<uint32_t>(modifiers.size());
    header.record_count   = static_cast<uint32_t>(records.size());
    header.payload_size   = payload.size();

    std::vector<uint8_t> block;
    Append(&block, header);
    block.insert(block.end(), body.begin(), body.end());
    return block;
}

std::vector<uint8_t> WriteFillMemoryBlock(format::HandleId memory_id, uint64_t offset, const std::vector<uint8_t>& data)
{
    format::FillMemoryCommandHeader header{};
    header.meta_header.block_header.type = format::BlockType::kMetaDataBlock;
    header.meta_header.block_header.size = sizeof(header) - sizeof(format::BlockHeader) + data.size();
    header.meta_header.meta_data_id =
        format::MakeMetaDataId(format::ApiFamily_Vulkan, format::MetaDataType::kFillMemoryCommand);
    header.thread_id     = 3;
    header.memory_id     = memory_id;
    header.memory_offset = offset;
    header.memory_size   = data.size();

    std::vector<uint8_t> block;
    Append(&block, header);
    block.insert(block.end(), data.begin(), data.end());
    return block;
}

// Parses one block and dispatches it to the decoder, as replay does.
void ParseAndDispatch(decode::BlockParser* parser, decode::VulkanDecoder* decoder, std::vector<uint8_t>* block)
{
    decode::BlockBuffer block_buffer;
    block_buffer.Reset(block->data(), block->size());

    decode::ParsedBlock& parsed_block = parser->ParseBlock(block_buffer);
    REQUIRE(parsed_block.IsReady());

    if (parsed_block.Holds<decode::FillMemory2Args>())
    {
        const auto& args = parsed_block.Get<decode::FillMemory2Args>();
        decoder->DispatchFillMemoryCommand2(args.command_header, args.data);
    }
    else
    {
        REQUIRE(parsed_block.Holds<decode::FillMemoryArgs>());
        const auto& args = parsed_block.Get<decode::FillMemoryArgs>();
        decoder->DispatchFillMemoryCommand(args.thread_id, args.memory_id, args.offset, args.data_size, args.data);
    }
}

void RequireFill(const FillMemoryRecorder::Fill& fill, format::HandleId memory_id, const TestRecord& record)
{
    REQUIRE(fill.memory_id == memory_id);
    REQUIRE(fill.offset == record.offset);
    REQUIRE(fill.data == record.data);
}

} // namespace

TEST_CASE("A FillMemoryCommand2 block is split into one fill per record", "[fill_memory_2]")
{
    std::unique_ptr<util::Compressor> compressor(format::CreateCompressor(format::CompressionType::kLz4));
    REQUIRE(compressor != nullptr);

    const bool compressed = GENERATE(false, true);
    INFO("compressed: " << compressed);

    // Sparse, out-of-order offsets and sizes that differ, so a stride or ordering bug shows.
    const std::vector<TestRecord> records       = { { 4096, MakeData(1000, 10) },
                                                    { 16, MakeData(3, 50) },
                                                    { 70000, MakeData(257, 90) } };
    const std::vector<uint8_t>    old_fill_data = MakeData(64, 130);

    // An old-format fill on the same memory, before and after, must still work next to the new block.
    std::vector<uint8_t> old_block_before = WriteFillMemoryBlock(12, 128, old_fill_data);
    std::vector<uint8_t> new_block = WriteFillMemory2Block(12, {}, records, compressed ? compressor.get() : nullptr);
    std::vector<uint8_t> old_block_after = WriteFillMemoryBlock(12, 256, old_fill_data);

    bool err_triggered = false;
    auto err_handler   = [&err_triggered](decode::BlockIOError, const char*) { err_triggered = true; };

    decode::BlockParser   parser(err_handler, compressor.get());
    decode::VulkanDecoder decoder;
    FillMemoryRecorder    recorder;
    decoder.AddConsumer(&recorder);

    ParseAndDispatch(&parser, &decoder, &old_block_before);
    ParseAndDispatch(&parser, &decoder, &new_block);
    ParseAndDispatch(&parser, &decoder, &old_block_after);

    REQUIRE_FALSE(err_triggered);
    REQUIRE(recorder.fills.size() == 5);
    RequireFill(recorder.fills[0], 12, { 128, old_fill_data });
    RequireFill(recorder.fills[1], 12, records[0]);
    RequireFill(recorder.fills[2], 12, records[1]);
    RequireFill(recorder.fills[3], 12, records[2]);
    RequireFill(recorder.fills[4], 12, { 256, old_fill_data });
}

TEST_CASE("A FillMemoryCommand2 reader skips modifiers by size", "[fill_memory_2]")
{
    // Modifier sizes that are not a multiple of the record header size, so a wrong skip misreads the records.
    const std::vector<TestModifier> modifiers = { { 0xffff0001, MakeData(5, 1) }, { 0xffff0002, MakeData(13, 2) } };
    const std::vector<TestRecord>   records   = { { 0, MakeData(32, 20) }, { 512, MakeData(9, 40) } };

    std::vector<uint8_t> block = WriteFillMemory2Block(7, modifiers, records, nullptr);

    bool err_triggered = false;
    auto err_handler   = [&err_triggered](decode::BlockIOError, const char*) { err_triggered = true; };

    decode::BlockParser   parser(err_handler, nullptr);
    decode::VulkanDecoder decoder;
    FillMemoryRecorder    recorder;
    decoder.AddConsumer(&recorder);

    ParseAndDispatch(&parser, &decoder, &block);

    REQUIRE_FALSE(err_triggered);
    REQUIRE(recorder.fills.size() == 2);
    RequireFill(recorder.fills[0], 7, records[0]);
    RequireFill(recorder.fills[1], 7, records[1]);
}

TEST_CASE("A truncated FillMemoryCommand2 block is dropped whole", "[fill_memory_2]")
{
    const std::vector<TestRecord> records = { { 0, MakeData(32, 20) }, { 512, MakeData(9, 40) } };
    std::vector<uint8_t>          block   = WriteFillMemory2Block(7, {}, records, nullptr);

    // Claim one more record than the payload holds. The first two are intact, but none may be written.
    format::FillMemoryCommand2Header header{};
    std::memcpy(&header, block.data(), sizeof(header));
    ++header.record_count;
    std::memcpy(block.data(), &header, sizeof(header));

    decode::BlockParser   parser([](decode::BlockIOError, const char*) {}, nullptr);
    decode::VulkanDecoder decoder;
    FillMemoryRecorder    recorder;
    decoder.AddConsumer(&recorder);

    ParseAndDispatch(&parser, &decoder, &block);

    REQUIRE(recorder.fills.empty());
}

TEST_CASE("FillMemoryCommand2 modifiers reach the consumer, unknown ones are skipped by size", "[fill_memory_2]")
{
    // Three ranges, so a wrong step between them shows.
    const std::vector<format::ResourceValueRange> values = {
        MakeRange(format::ResourceValueType::kBufferDeviceAddress, 4100, 5, 24),
        MakeRange(format::ResourceValueType::kShaderGroupHandle, 16, 3, 64, 0x1122334455),
        MakeRange(format::ResourceValueType::kAccelerationStructureAddress, 0x123456789a)
    };

    // Unknown modifiers before and after the known one, with sizes that are not a multiple of 4 or 8.
    const std::vector<TestModifier> modifiers = { { 0xffff0001, MakeData(5, 1) },
                                                  MakeResourceValuesModifier(values),
                                                  { 0xffff0002, MakeData(13, 2) } };
    const std::vector<TestRecord>   records   = { { 0, MakeData(32, 20) }, { 512, MakeData(9, 40) } };

    std::vector<uint8_t> block = WriteFillMemory2Block(7, modifiers, records, nullptr);

    bool err_triggered = false;
    auto err_handler   = [&err_triggered](decode::BlockIOError, const char*) { err_triggered = true; };

    decode::BlockParser   parser(err_handler, nullptr);
    decode::VulkanDecoder decoder;
    FillMemory2Recorder   recorder;
    decoder.AddConsumer(&recorder);

    ParseAndDispatch(&parser, &decoder, &block);

    REQUIRE_FALSE(err_triggered);
    REQUIRE(recorder.received_modifiers.size() == 1);

    const decode::FillMemoryModifiers& received = recorder.received_modifiers[0];
    REQUIRE(received.unknown_ids == std::vector<uint32_t>{ 0xffff0001, 0xffff0002 });
    REQUIRE(received.resource_values.size() == values.size());
    for (size_t i = 0; i < values.size(); ++i)
    {
        REQUIRE(received.resource_values[i].type == values[i].type);
        REQUIRE(received.resource_values[i].offset == values[i].offset);
        REQUIRE(received.resource_values[i].context_id == values[i].context_id);
        REQUIRE(received.resource_values[i].count == values[i].count);
        REQUIRE(received.resource_values[i].stride == values[i].stride);
    }

    REQUIRE(recorder.fills.size() == 2);
    RequireFill(recorder.fills[0], 7, records[0]);
    RequireFill(recorder.fills[1], 7, records[1]);
}

TEST_CASE("A FillMemoryCommand2 block with malformed resource values is dropped whole", "[fill_memory_2]")
{
    // One byte short of, or past, a whole range.
    const int size_error = GENERATE(-1, 1);
    INFO("size error " << size_error);

    TestModifier modifier =
        MakeResourceValuesModifier({ MakeRange(format::ResourceValueType::kBufferDeviceAddress, 0) });
    modifier.data.resize(modifier.data.size() + size_error);

    const std::vector<TestRecord> records = { { 0, MakeData(32, 20) } };
    std::vector<uint8_t>          block   = WriteFillMemory2Block(7, { modifier }, records, nullptr);

    decode::BlockParser   parser([](decode::BlockIOError, const char*) {}, nullptr);
    decode::VulkanDecoder decoder;
    FillMemory2Recorder   recorder;
    decoder.AddConsumer(&recorder);

    ParseAndDispatch(&parser, &decoder, &block);

    REQUIRE(recorder.received_modifiers.empty());
    REQUIRE(recorder.fills.empty());
}

namespace
{

constexpr uint32_t kAddressSize = 8;
constexpr uint32_t kHandleSize  = 32;

// An address add carries across bytes, so a gather or scatter at the wrong place shows.
void MapTestAddress(uint8_t* value)
{
    uint64_t address = 0;
    std::memcpy(&address, value, sizeof(address));
    address += 0x0102030405060708ull;
    std::memcpy(value, &address, sizeof(address));
}

void MapTestHandle(uint8_t* value)
{
    std::reverse(value, value + kHandleSize);
}

std::vector<decode::FillMemoryRecord> MakeRecords(const std::vector<TestRecord>& test_records)
{
    std::vector<decode::FillMemoryRecord> records;
    for (const TestRecord& record : test_records)
    {
        records.push_back({ record.offset, record.data.size(), record.data.data() });
    }
    return records;
}

// Compares the patched records with a flat image of the memory.
void RequireImage(const decode::FillMemoryPatcher& patcher,
                  const std::vector<TestRecord>&   test_records,
                  const std::vector<uint8_t>&      image)
{
    const std::vector<decode::FillMemoryRecord>& records = patcher.GetRecords();
    REQUIRE(records.size() == test_records.size());
    for (size_t i = 0; i < records.size(); ++i)
    {
        INFO("record " << i);
        REQUIRE(records[i].offset == test_records[i].offset);
        REQUIRE(records[i].size == test_records[i].data.size());
        REQUIRE(records[i].data != test_records[i].data.data());
        REQUIRE(std::equal(records[i].data, records[i].data + records[i].size, image.begin() + records[i].offset));
    }
}

std::vector<uint8_t> MakeImage(const std::vector<TestRecord>& test_records, size_t size)
{
    std::vector<uint8_t> image(size, 0);
    for (const TestRecord& record : test_records)
    {
        std::copy(record.data.begin(), record.data.end(), image.begin() + record.offset);
    }
    return image;
}

} // namespace

TEST_CASE("FillMemoryPatcher maps values inside and across records", "[fill_memory_2]")
{
    // Records out of offset order, with a gap from 80 to 200.
    const std::vector<TestRecord> test_records = { { 64, MakeData(16, 10) },
                                                   { 0, MakeData(64, 30) },
                                                   { 200, MakeData(8, 70) } };
    const std::vector<TestRecord> original     = test_records;

    std::vector<uint8_t> image = MakeImage(test_records, 208);
    for (uint64_t offset : { 48, 60, 72, 200 })
    {
        MapTestAddress(image.data() + offset);
    }
    MapTestHandle(image.data() + 8);

    decode::FillMemoryPatcher patcher(MakeRecords(test_records));

    // Three addresses, 12 bytes apart. The one at 60 spans the records at 0 and 64.
    REQUIRE(patcher.Patch(
        MakeRange(format::ResourceValueType::kBufferDeviceAddress, 48, 3, 12), kAddressSize, MapTestAddress));
    // Exactly the record at 200, the last value that fits.
    REQUIRE(
        patcher.Patch(MakeRange(format::ResourceValueType::kBufferDeviceAddress, 200), kAddressSize, MapTestAddress));
    REQUIRE(patcher.Patch(MakeRange(format::ResourceValueType::kShaderGroupHandle, 8), kHandleSize, MapTestHandle));

    RequireImage(patcher, test_records, image);

    // The fill data of the block is not touched.
    for (size_t i = 0; i < original.size(); ++i)
    {
        REQUIRE(test_records[i].data == original[i].data);
    }
}

TEST_CASE("FillMemoryPatcher skips values outside the records", "[fill_memory_2]")
{
    // A gap from 80 to 88.
    const std::vector<TestRecord> test_records = { { 64, MakeData(16, 10) },
                                                   { 0, MakeData(64, 30) },
                                                   { 88, MakeData(16, 50) } };

    struct Skip
    {
        uint64_t offset;
        uint32_t value_size;
    };
    const Skip skip = GENERATE(Skip{ 76, kAddressSize },  // half inside
                               Skip{ 60, kHandleSize },   // gap inside
                               Skip{ 97, kAddressSize },  // one byte past the end
                               Skip{ 300, kAddressSize }, // outside
                               Skip{ 0, 200 });           // bigger than all records
    INFO("offset " << skip.offset);

    decode::FillMemoryPatcher patcher(MakeRecords(test_records));

    bool mapped = false;
    REQUIRE_FALSE(patcher.Patch(MakeRange(format::ResourceValueType::kBufferDeviceAddress, skip.offset),
                                skip.value_size,
                                [&mapped](uint8_t*) { mapped = true; }));
    REQUIRE_FALSE(mapped);
    RequireImage(patcher, test_records, MakeImage(test_records, 104));
}

TEST_CASE("FillMemoryPatcher skips single values of a range", "[fill_memory_2]")
{
    // A gap from 80 to 88.
    const std::vector<TestRecord> test_records = { { 0, MakeData(80, 30) }, { 88, MakeData(16, 50) } };

    // The values at 64 and 96 are inside, the one at 80 is in the gap. All later ones are past the end.
    const uint32_t count = GENERATE(3u, 0xffffffffu);
    INFO("count " << count);

    std::vector<uint8_t> image = MakeImage(test_records, 104);
    MapTestAddress(image.data() + 64);
    MapTestAddress(image.data() + 96);

    decode::FillMemoryPatcher patcher(MakeRecords(test_records));
    REQUIRE_FALSE(patcher.Patch(
        MakeRange(format::ResourceValueType::kBufferDeviceAddress, 64, count, 16), kAddressSize, MapTestAddress));
    RequireImage(patcher, test_records, image);
}

TEST_CASE("FillMemoryPatcher rejects overlapping values", "[fill_memory_2]")
{
    const std::vector<TestRecord> test_records = { { 0, MakeData(64, 30) } };
    const uint32_t                stride       = GENERATE(0u, 7u);
    INFO("stride " << stride);

    decode::FillMemoryPatcher patcher(MakeRecords(test_records));
    REQUIRE_FALSE(patcher.Patch(
        MakeRange(format::ResourceValueType::kBufferDeviceAddress, 0, 2, stride), kAddressSize, MapTestAddress));
    RequireImage(patcher, test_records, MakeImage(test_records, 64));
}

TEST_CASE("MapVulkanResourceValue maps capture addresses to replay addresses", "[fill_memory_2]")
{
    constexpr VkDeviceAddress kBufferCapture = 0x10000;
    constexpr VkDeviceAddress kBufferReplay  = 0x90000;
    constexpr VkDeviceSize    kBufferSize    = 0x100;
    constexpr VkDeviceAddress kASCapture     = 0x20000;
    constexpr VkDeviceAddress kASReplay      = 0xa0000;

    decode::VulkanObjectInfoTable      object_info_table;
    decode::VulkanDeviceAddressTracker address_tracker(object_info_table);

    decode::VulkanBufferInfo buffer_info;
    buffer_info.handle          = reinterpret_cast<VkBuffer>(uint64_t{ 1 }); // the table drops null handles
    buffer_info.capture_id      = 1;
    buffer_info.capture_address = kBufferCapture;
    buffer_info.replay_address  = kBufferReplay;
    buffer_info.size            = kBufferSize;
    object_info_table.AddVkBufferInfo(std::move(buffer_info));
    REQUIRE(object_info_table.GetVkBufferInfo(1) != nullptr);
    address_tracker.TrackBuffer(object_info_table.GetVkBufferInfo(1));

    decode::VulkanAccelerationStructureKHRInfo as_info;
    as_info.handle          = reinterpret_cast<VkAccelerationStructureKHR>(uint64_t{ 2 });
    as_info.capture_id      = 2;
    as_info.capture_address = kASCapture;
    as_info.replay_address  = kASReplay;
    object_info_table.AddVkAccelerationStructureKHRInfo(std::move(as_info));
    REQUIRE(object_info_table.GetVkAccelerationStructureKHRInfo(2) != nullptr);
    address_tracker.TrackAccelerationStructure(object_info_table.GetVkAccelerationStructureKHRInfo(2));

    using Type = format::ResourceValueType;
    struct Case
    {
        Type            type;
        VkDeviceAddress input;
        VkDeviceAddress expected;
    };
    const std::vector<Case> cases = {
        { Type::kBufferDeviceAddress, kBufferCapture, kBufferReplay },                              // buffer start
        { Type::kBufferDeviceAddress, kBufferCapture + 0x48, kBufferReplay + 0x48 },                // inside the buffer
        { Type::kBufferDeviceAddress, kBufferCapture + kBufferSize, kBufferCapture + kBufferSize }, // one past the end
        { Type::kBufferDeviceAddress, 0, 0 },                                                       // null
        { Type::kAccelerationStructureAddress, kASCapture, kASReplay },                             // known AS
        { Type::kAccelerationStructureAddress, kASCapture + 8, kASCapture + 8 },                    // not an AS start
    };

    // One record holds all values, so the test also runs them through FillMemoryPatcher.
    std::vector<uint8_t> data(cases.size() * sizeof(VkDeviceAddress));
    for (size_t i = 0; i < cases.size(); ++i)
    {
        std::memcpy(data.data() + i * sizeof(VkDeviceAddress), &cases[i].input, sizeof(VkDeviceAddress));
    }

    decode::FillMemoryPatcher patcher({ { 0, data.size(), data.data() } });
    for (size_t i = 0; i < cases.size(); ++i)
    {
        const Type type = cases[i].type;
        REQUIRE(patcher.Patch(MakeRange(type, i * sizeof(VkDeviceAddress)),
                              decode::GetVulkanResourceValueSize(type),
                              [&address_tracker, type](uint8_t* value) {
                                  decode::MapVulkanResourceValue(address_tracker, type, value);
                              }));
    }

    for (size_t i = 0; i < cases.size(); ++i)
    {
        INFO("case " << i);
        VkDeviceAddress result = 0;
        std::memcpy(&result, patcher.GetRecords()[0].data + i * sizeof(VkDeviceAddress), sizeof(result));
        REQUIRE(result == cases[i].expected);
    }

    // Has its own mapping function.
    REQUIRE(decode::GetVulkanResourceValueSize(Type::kShaderGroupHandle) == 0);
}

TEST_CASE("MapVulkanShaderGroupHandle maps handles with the map of one pipeline", "[fill_memory_2]")
{
    using Handle = graphics::shader_group_handle_t;

    const auto make_handle = [](uint8_t seed) { return Handle(MakeData(kHandleSize, seed).data(), kHandleSize); };

    const std::unordered_map<Handle, Handle> handle_map = {
        { make_handle(10), make_handle(110) },
        { make_handle(20), make_handle(30) }, // the replay value is the capture value of the next one
        { make_handle(30), make_handle(130) },
        { make_handle(40), make_handle(50) }, // the replay value maps to itself
        { make_handle(50), make_handle(50) },
    };

    struct Case
    {
        uint8_t input;
        uint8_t expected;
    };
    const Case test_case = GENERATE(Case{ 10, 110 },
                                    Case{ 20, 20 }, // the address replacer would map 30 again
                                    Case{ 30, 130 },
                                    Case{ 40, 50 },
                                    Case{ 50, 50 },
                                    Case{ 60, 60 }); // unknown
    INFO("handle " << static_cast<uint32_t>(test_case.input));

    Handle     value  = make_handle(test_case.input);
    const bool mapped = decode::MapVulkanShaderGroupHandle(handle_map, kHandleSize, value.data);
    REQUIRE(value == make_handle(test_case.expected));
    REQUIRE(mapped == ((test_case.input != 20) && (test_case.input != 60)));
}

TEST_CASE("VulkanMappedGroupHandles covers regions of one pipeline only", "[fill_memory_2]")
{
    decode::VulkanMappedGroupHandles handles;
    handles.Add(64, 1);
    handles.Add(128, 1);
    handles.Add(192, 2);

    REQUIRE(handles.Covers(64, 32, 32, 1));
    REQUIRE(handles.Covers(64, 128, 64, 1));
    REQUIRE(handles.Covers(64, 128, 0, 1));        // only the first record is used
    REQUIRE(handles.Covers(64, 64 + 31, 64, 1));   // no room for a second handle
    REQUIRE_FALSE(handles.Covers(64, 96, 32, 1));  // no handle at 96
    REQUIRE_FALSE(handles.Covers(64, 192, 64, 1)); // the last one belongs to pipeline 2
    REQUIRE_FALSE(handles.Covers(64, 32, 32, 2));
    REQUIRE_FALSE(handles.Covers(72, 32, 32, 1));
    REQUIRE_FALSE(handles.Covers(64, 16, 16, 1)); // smaller than a handle

    // Overlaps the last byte of the one at 64 and the first byte of the one at 128.
    handles.Remove(95, 129);
    REQUIRE_FALSE(handles.Covers(64, 32, 32, 1));
    REQUIRE_FALSE(handles.Covers(128, 32, 32, 1));
    REQUIRE(handles.Covers(192, 32, 32, 2));

    // Touches it at both ends only.
    handles.Remove(0, 192);
    handles.Remove(224, 300);
    REQUIRE(handles.Covers(192, 32, 32, 2));
}

TEST_CASE("VulkanMappedGroupHandles maps handles in fills without marks", "[fill_memory_2]")
{
    using Handles = decode::VulkanMappedGroupHandles;
    using Handle  = graphics::shader_group_handle_t;

    const auto make_handle = [](uint8_t seed) { return Handle(MakeData(kHandleSize, seed).data(), kHandleSize); };

    const Handles::HandleMap handle_map     = { { make_handle(10), make_handle(110) } };
    const auto               get_handle_map = [&handle_map](format::HandleId pipeline_id) {
        return (pipeline_id == 1) ? &handle_map : nullptr;
    };

    Handles handles;
    handles.Add(100, 1);
    handles.Add(164, 1);
    handles.Add(228, 2); // the pipeline is gone

    std::vector<uint8_t> storage;

    SECTION("a fill next to the handles is not copied")
    {
        const std::vector<uint8_t> data = MakeData(32, 10);
        REQUIRE(handles.MapFill(132, data.size(), data.data(), get_handle_map, &storage) == data.data());
        REQUIRE(handles.Covers(100, 96, 64, 1));
    }

    SECTION("known handles are mapped, places with other data are removed")
    {
        // Offsets 90 to 270: a known handle at 100, other data at 164, a known handle at 228.
        std::vector<uint8_t> data = MakeData(180, 50);
        std::memcpy(data.data() + 10, make_handle(10).data, kHandleSize);
        std::memcpy(data.data() + 138, make_handle(10).data, kHandleSize);
        const std::vector<uint8_t> original = data;
        std::vector<uint8_t>       expected = data;
        std::memcpy(expected.data() + 10, make_handle(110).data, kHandleSize);

        const uint8_t* result = handles.MapFill(90, data.size(), data.data(), get_handle_map, &storage);
        REQUIRE(std::vector<uint8_t>(result, result + data.size()) == expected);
        REQUIRE(data == original);
        REQUIRE(handles.Covers(100, 32, 32, 1));
        REQUIRE_FALSE(handles.Covers(164, 32, 32, 1));
        REQUIRE_FALSE(handles.Covers(228, 32, 32, 2));
    }

    SECTION("a handle that is overwritten in part is removed")
    {
        const std::vector<uint8_t> data = MakeData(33, 10);
        REQUIRE(handles.MapFill(131, data.size(), data.data(), get_handle_map, &storage) == data.data());
        REQUIRE_FALSE(handles.Covers(100, 32, 32, 1));
        REQUIRE(handles.Covers(164, 32, 32, 1));
    }
}
