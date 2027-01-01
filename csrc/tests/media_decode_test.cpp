#include "engine/media/prepare.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {

void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

template <typename Exception> void expect_error(auto&& operation, const char* message) {
    try {
        operation();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error(message);
}

void push_u16_le(std::string& out, std::uint16_t v) {
    out.push_back(static_cast<char>(v & 0xff));
    out.push_back(static_cast<char>((v >> 8) & 0xff));
}

void push_u32_le(std::string& out, std::uint32_t v) {
    out.push_back(static_cast<char>(v & 0xff));
    out.push_back(static_cast<char>((v >> 8) & 0xff));
    out.push_back(static_cast<char>((v >> 16) & 0xff));
    out.push_back(static_cast<char>((v >> 24) & 0xff));
}

void push_u32_be(std::string& out, std::uint32_t v) {
    out.push_back(static_cast<char>((v >> 24) & 0xff));
    out.push_back(static_cast<char>((v >> 16) & 0xff));
    out.push_back(static_cast<char>((v >> 8) & 0xff));
    out.push_back(static_cast<char>(v & 0xff));
}

std::uint32_t crc32(const std::uint8_t* data, std::size_t size) {
    std::uint32_t crc = 0xffffffffu;
    for (std::size_t i = 0; i < size; ++i) {
        crc ^= data[i];
        for (int bit = 0; bit < 8; ++bit)
            crc = (crc >> 1) ^ (0xedb88320u & (0u - (crc & 1u)));
    }
    return ~crc;
}

std::uint32_t adler32(const std::uint8_t* data, std::size_t size) {
    std::uint32_t s1 = 1;
    std::uint32_t s2 = 0;
    for (std::size_t i = 0; i < size; ++i) {
        s1 = (s1 + data[i]) % 65521u;
        s2 = (s2 + s1) % 65521u;
    }
    return (s2 << 16) | s1;
}

void append_png_chunk(std::string& out, const char type[4], const std::string& body) {
    push_u32_be(out, static_cast<std::uint32_t>(body.size()));
    std::string payload(type, 4);
    payload.append(body);
    out.append(payload);
    push_u32_be(out, crc32(reinterpret_cast<const std::uint8_t*>(payload.data()), payload.size()));
}

// Builds a valid uncompressed-deflate RGB24 PNG in memory (exercises image_png_pipe + png + zlib).
std::string make_png_rgb24(int width, int height, std::uint8_t r, std::uint8_t g, std::uint8_t b) {
    std::string png("\x89PNG\r\n\x1a\n", 8);
    std::string ihdr;
    push_u32_be(ihdr, static_cast<std::uint32_t>(width));
    push_u32_be(ihdr, static_cast<std::uint32_t>(height));
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // color type: RGB
    ihdr.push_back(0);
    ihdr.push_back(0);
    ihdr.push_back(0);
    append_png_chunk(png, "IHDR", ihdr);

    std::string raw;
    for (int y = 0; y < height; ++y) {
        raw.push_back(0); // filter type: None
        for (int x = 0; x < width; ++x) {
            raw.push_back(static_cast<char>(r));
            raw.push_back(static_cast<char>(g));
            raw.push_back(static_cast<char>(b));
        }
    }
    std::string zdata;
    zdata.push_back(0x78);
    zdata.push_back(0x01);
    zdata.push_back(0x01); // final stored block
    const auto len = static_cast<std::uint16_t>(raw.size());
    push_u16_le(zdata, len);
    push_u16_le(zdata, static_cast<std::uint16_t>(~len));
    zdata.append(raw);
    push_u32_be(zdata, adler32(reinterpret_cast<const std::uint8_t*>(raw.data()), raw.size()));
    append_png_chunk(png, "IDAT", zdata);
    append_png_chunk(png, "IEND", {});
    return png;
}

std::string make_wav_pcm16_stereo(int sample_rate, int frames, std::int16_t left_val, std::int16_t right_val) {
    const std::uint32_t data_bytes = static_cast<std::uint32_t>(frames) * 2 * 2;
    std::string wav;
    wav.append("RIFF", 4);
    push_u32_le(wav, 36 + data_bytes);
    wav.append("WAVE", 4);
    wav.append("fmt ", 4);
    push_u32_le(wav, 16);
    push_u16_le(wav, 1); // PCM
    push_u16_le(wav, 2); // stereo
    push_u32_le(wav, static_cast<std::uint32_t>(sample_rate));
    push_u32_le(wav, static_cast<std::uint32_t>(sample_rate) * 4);
    push_u16_le(wav, 4);
    push_u16_le(wav, 16);
    wav.append("data", 4);
    push_u32_le(wav, data_bytes);
    for (int i = 0; i < frames; ++i) {
        push_u16_le(wav, static_cast<std::uint16_t>(left_val));
        push_u16_le(wav, static_cast<std::uint16_t>(right_val));
    }
    return wav;
}

// Builds a valid RIFF AVI containing N solid-color BGR24 frames at a given fps.
std::string make_raw_avi(int width, int height, int fps, const std::vector<std::array<std::uint8_t, 3>>& colors) {
    const std::uint32_t stride = (static_cast<std::uint32_t>(width) * 3 + 3) & ~3u;
    const std::uint32_t frame_bytes = stride * static_cast<std::uint32_t>(height);
    const std::uint32_t frame_count = static_cast<std::uint32_t>(colors.size());

    std::string avih;
    push_u32_le(avih, static_cast<std::uint32_t>(1000000 / fps)); // dwMicroSecPerFrame
    push_u32_le(avih, frame_bytes * static_cast<std::uint32_t>(fps));
    push_u32_le(avih, 0);
    push_u32_le(avih, 0x10); // AVIF_HASINDEX
    push_u32_le(avih, frame_count);
    push_u32_le(avih, 0);
    push_u32_le(avih, 1); // dwStreams
    push_u32_le(avih, frame_bytes);
    push_u32_le(avih, static_cast<std::uint32_t>(width));
    push_u32_le(avih, static_cast<std::uint32_t>(height));
    for (int i = 0; i < 4; ++i)
        push_u32_le(avih, 0);

    std::string strh;
    strh.append("vids", 4);
    strh.append("DIB ", 4);
    push_u32_le(strh, 0);
    push_u16_le(strh, 0);
    push_u16_le(strh, 0);
    push_u32_le(strh, 0);
    push_u32_le(strh, 1);                               // dwScale
    push_u32_le(strh, static_cast<std::uint32_t>(fps)); // dwRate
    push_u32_le(strh, 0);
    push_u32_le(strh, frame_count);
    push_u32_le(strh, frame_bytes);
    push_u32_le(strh, 0);
    push_u32_le(strh, 0);
    push_u16_le(strh, 0);
    push_u16_le(strh, 0);
    push_u16_le(strh, static_cast<std::uint16_t>(width));
    push_u16_le(strh, static_cast<std::uint16_t>(height));

    std::string strf;
    push_u32_le(strf, 40);
    push_u32_le(strf, static_cast<std::uint32_t>(width));
    push_u32_le(strf, static_cast<std::uint32_t>(height));
    push_u16_le(strf, 1);
    push_u16_le(strf, 24);
    push_u32_le(strf, 0); // BI_RGB
    push_u32_le(strf, frame_bytes);
    push_u32_le(strf, 0);
    push_u32_le(strf, 0);
    push_u32_le(strf, 0);
    push_u32_le(strf, 0);

    auto chunk = [](const char id[4], const std::string& body) {
        std::string out(id, 4);
        push_u32_le(out, static_cast<std::uint32_t>(body.size()));
        out.append(body);
        if (body.size() & 1u)
            out.push_back('\0');
        return out;
    };
    auto list = [&](const char id[4], const std::string& body) {
        std::string payload(id, 4);
        payload.append(body);
        return chunk("LIST", payload);
    };

    const std::string strl = list("strl", chunk("strh", strh) + chunk("strf", strf));
    const std::string hdrl = list("hdrl", chunk("avih", avih) + strl);

    std::string movi_body;
    std::string idx1_body;
    for (const auto& rgb : colors) {
        const std::uint32_t offset = static_cast<std::uint32_t>(movi_body.size()) + 4;
        std::string frame(frame_bytes, '\0');
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const std::size_t pos = static_cast<std::size_t>(y) * stride + static_cast<std::size_t>(x) * 3;
                frame[pos + 0] = static_cast<char>(rgb[2]); // B
                frame[pos + 1] = static_cast<char>(rgb[1]); // G
                frame[pos + 2] = static_cast<char>(rgb[0]); // R
            }
        }
        movi_body.append(chunk("00db", frame));
        idx1_body.append("00db", 4);
        push_u32_le(idx1_body, 0x10); // AVIIF_KEYFRAME
        push_u32_le(idx1_body, offset);
        push_u32_le(idx1_body, frame_bytes);
    }

    const std::string body = std::string("AVI ", 4) + hdrl + list("movi", movi_body) + chunk("idx1", idx1_body);
    std::string avi("RIFF", 4);
    push_u32_le(avi, static_cast<std::uint32_t>(body.size()));
    avi.append(body);
    return avi;
}

} // namespace

int main() {
    try {
        using tyloi::media::DecodeControl;
        using tyloi::media::VideoSampling;

        // 1. Decode PNG image in memory and run image processor end-to-end.
        const std::string png = make_png_rgb24(4, 4, 200, 100, 50);
        const auto image = tyloi::media::decode_encoded({"image_url", "user", png}, 1024ULL * 1024);
        require(image.width == 4 && image.height == 4 && image.data.size() == std::size_t{4} * 4 * 3,
                "PNG decode size mismatch");
        const auto* px = reinterpret_cast<const std::uint8_t*>(image.data.data());
        require(px[0] == 200 && px[1] == 100 && px[2] == 50, "PNG pixel mismatch");

        const auto prepared_image =
            tyloi::media::prepare_encoded({"qwen_image", {"describe"}, {{"image_url", "user", png}}});
        require(prepared_image.output.placeholders.size() == 1, "PNG placeholder count mismatch");
        require(prepared_image.output.tensors.count("pixel_values") == 1, "PNG pixel_values missing");

        // 2. Decode stereo 8kHz PCM16 WAV -> 16kHz mono f32le and run MiniCPM audio processor.
        const std::string wav = make_wav_pcm16_stereo(8000, 1600, 16384, 16384);
        const auto audio = tyloi::media::decode_encoded({"input_audio", "user", wav}, 1024ULL * 1024);
        require(audio.data.size() == 3200 * sizeof(float), "WAV resample length mismatch");
        require(tyloi::media::decode_encoded({"input_audio", "user", wav}, audio.data.size()).data == audio.data,
                "Exact audio budget was rejected");
        float sample = 0.0f;
        std::memcpy(&sample, audio.data.data() + 1000 * sizeof(float), sizeof(float));
        if (!(std::abs(sample - 0.5f) < 0.05f))
            throw std::runtime_error("WAV resampled amplitude mismatch: got " + std::to_string(sample) +
                                     ", samples=" + std::to_string(audio.data.size() / sizeof(float)));

        const auto prepared_audio = tyloi::media::prepare_encoded({"minicpm", {}, {{"input_audio", "user", wav}}});
        require(prepared_audio.output.placeholders.size() == 1, "Audio placeholder count mismatch");

        // 3. Decode multi-frame AVI video with frame selection and run Qwen grid video processor.
        const std::string avi = make_raw_avi(4, 4, 2, {{255, 0, 0}, {0, 255, 0}, {0, 0, 255}, {255, 255, 0}});
        const auto video =
            tyloi::media::decode_encoded({"video_url", "user", avi}, 1024ULL * 1024, {}, VideoSampling::qwen);
        require(video.width == 4 && video.height == 4 && video.indices == std::vector<int>({0, 1, 2, 3}) &&
                    video.data.size() == std::size_t{4} * 4 * 4 * 3,
                "Qwen video decode metadata mismatch");
        const auto* vpx = reinterpret_cast<const std::uint8_t*>(video.data.data());
        require(vpx[0] == 255 && vpx[1] == 0 && vpx[2] == 0, "Selected frame 0 color mismatch");
        require(vpx[2 * 4 * 4 * 3 + 0] == 0 && vpx[2 * 4 * 4 * 3 + 1] == 0 && vpx[2 * 4 * 4 * 3 + 2] == 255,
                "Selected frame 2 color mismatch");

        const auto prepared_video = tyloi::media::prepare_encoded({"qwen_grid", {}, {{"video_url", "user", avi}}});
        require(prepared_video.output.placeholders.size() == 1 &&
                    prepared_video.output.tensors.count("video_grid_thw") == 1,
                "Video grid preparation mismatch");

        expect_error<std::invalid_argument>([&] { tyloi::media::decode_encoded({"image_url", "user", avi}, 1024); },
                                            "Video container was accepted as image input");
        expect_error<std::length_error>([&] { tyloi::media::decode_encoded({"image_url", "user", png}, 8); },
                                        "Oversized decoded image was accepted");
        expect_error<std::runtime_error>(
            [&] { tyloi::media::prepare_encoded({"qwen_image", {"<|image_pad|>"}, {{"image_url", "user", png}}}); },
            "Reserved media token was accepted");

        // Exercise both partial construction and failures with a live resampler.
        for (int i = 0; i < 64; ++i) {
            expect_error<std::invalid_argument>(
                [] { tyloi::media::decode_encoded({"image_url", "user", "broken"}, 1024); },
                "Corrupt image was accepted");
            expect_error<std::length_error>(
                [&] { tyloi::media::decode_encoded({"input_audio", "user", wav}, audio.data.size() - 1); },
                "Audio resampling exceeded its budget");
        }
        require(tyloi::media::decode_encoded({"image_url", "user", png}, 1024).data == image.data,
                "Decoder failed after an exception");

        constexpr std::size_t rgb_bytes = 4ULL * 4 * 3;
        const std::string long_avi =
            make_raw_avi(4, 4, 2, std::vector<std::array<std::uint8_t, 3>>(4096, {20, 30, 40}));
        const tyloi::media::EncodedInput clip{"video_url", "user", long_avi};
        int checks = 0;
        DecodeControl cancelled{.cancelled = [&] { return ++checks > 100; }};
        try {
            tyloi::media::prepare_encoded({"qwen_grid", {}, {clip}}, cancelled);
            throw std::runtime_error("Cancelled media decode did not stop");
        } catch (const std::system_error& error) {
            require(error.code() == std::errc::operation_canceled, "Wrong cancellation error");
        }
        DecodeControl expired{.deadline = std::chrono::steady_clock::now()};
        try {
            tyloi::media::decode_encoded({"input_audio", "user", wav}, 1024, expired);
            throw std::runtime_error("Expired media deadline was ignored");
        } catch (const std::system_error& error) {
            require(error.code() == std::errc::timed_out, "Wrong deadline error");
        }

        // A full probe would exhaust this allowance before reaching the end of the clip.
        checks = 0;
        DecodeControl early_stop{.cancelled = [&] { return ++checks > 2048; }};
        const auto mini = tyloi::media::decode_encoded(clip, 64 * rgb_bytes, early_stop, VideoSampling::minicpm);
        require(mini.indices.size() == 64 && mini.timestamps.size() == 64 && mini.data.size() == 64 * rgb_bytes,
                "MiniCPM did not stop at 64 frames");
        for (int i = 0; i < 64; ++i)
            require(mini.indices[i] == i * 2 && mini.timestamps[i] == i, "MiniCPM sampling mismatch");
        const auto d3 = tyloi::media::decode_encoded(clip, 32 * rgb_bytes, {}, VideoSampling::d3);
        require(d3.indices.size() == 32 && d3.indices.front() == 0 && d3.indices.back() == 4095 &&
                    d3.timestamps.back() == 2047.5,
                "D3 must sample the full clip");

        std::cout << "Media decode tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Media decode test failed: " << error.what() << '\n';
        return 1;
    }
}
