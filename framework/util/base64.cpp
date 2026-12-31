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

#include "util/base64.h"

#include <algorithm>

GFXRECON_BEGIN_NAMESPACE(gfxrecon)
GFXRECON_BEGIN_NAMESPACE(util)

static constexpr char kBase64Alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

std::string Base64Encode(const std::vector<uint8_t>& bytes)
{
    std::string text;
    text.reserve(((bytes.size() + 2) / 3) * 4);

    for (size_t offset = 0; offset < bytes.size(); offset += 3)
    {
        const size_t count = std::min<size_t>(3, bytes.size() - offset);

        uint32_t chunk = static_cast<uint32_t>(bytes[offset]) << 16;
        if (count > 1)
        {
            chunk |= static_cast<uint32_t>(bytes[offset + 1]) << 8;
        }
        if (count > 2)
        {
            chunk |= static_cast<uint32_t>(bytes[offset + 2]);
        }

        text.push_back(kBase64Alphabet[(chunk >> 18) & 0x3f]);
        text.push_back(kBase64Alphabet[(chunk >> 12) & 0x3f]);
        text.push_back((count > 1) ? kBase64Alphabet[(chunk >> 6) & 0x3f] : '=');
        text.push_back((count > 2) ? kBase64Alphabet[chunk & 0x3f] : '=');
    }

    return text;
}

// The value of one base64 character, or a negative number for a character outside the alphabet.
static int32_t Base64Value(char character)
{
    if ((character >= 'A') && (character <= 'Z'))
    {
        return character - 'A';
    }
    if ((character >= 'a') && (character <= 'z'))
    {
        return character - 'a' + 26;
    }
    if ((character >= '0') && (character <= '9'))
    {
        return character - '0' + 52;
    }
    if (character == '+')
    {
        return 62;
    }
    if (character == '/')
    {
        return 63;
    }
    return -1;
}

bool Base64Decode(const std::string& text, std::vector<uint8_t>& bytes)
{
    bytes.clear();

    if ((text.size() % 4) != 0)
    {
        return false;
    }

    bytes.reserve((text.size() / 4) * 3);

    for (size_t offset = 0; offset < text.size(); offset += 4)
    {
        uint32_t chunk   = 0;
        size_t   padding = 0;

        for (size_t index = 0; index < 4; ++index)
        {
            const char character = text[offset + index];
            int32_t    value     = 0;

            if (character == '=')
            {
                // Padding takes at most the last two characters of the last group.
                if (((offset + 4) != text.size()) || (index < 2))
                {
                    return false;
                }
                ++padding;
            }
            else
            {
                value = Base64Value(character);
                if ((value < 0) || (padding != 0))
                {
                    return false;
                }
            }

            chunk = (chunk << 6) | static_cast<uint32_t>(value);
        }

        bytes.push_back(static_cast<uint8_t>((chunk >> 16) & 0xff));
        if (padding < 2)
        {
            bytes.push_back(static_cast<uint8_t>((chunk >> 8) & 0xff));
        }
        if (padding < 1)
        {
            bytes.push_back(static_cast<uint8_t>(chunk & 0xff));
        }
    }

    return true;
}

GFXRECON_END_NAMESPACE(util)
GFXRECON_END_NAMESPACE(gfxrecon)
