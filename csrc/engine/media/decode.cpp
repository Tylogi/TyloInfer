#include "prepare.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <system_error>
#include <tuple>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
#include <libavutil/avstring.h>
#include <libavutil/dict.h>
#include <libavutil/log.h>
#include <libavutil/mem.h>
#include <libavutil/opt.h>
#include <libswresample/swresample.h>
#include <libswscale/swscale.h>
}

namespace tyloi::media {
namespace {

static_assert(std::endian::native == std::endian::little && sizeof(float) == 4, "PCM requires f32le");

constexpr int kMaxDimension = 32768;
constexpr std::int64_t kMaxPixels = 33554432;
constexpr int kMaxProbedFrames = 1'000'000;
constexpr int kAudioSampleRate = 16000;
constexpr int kAvioBufferSize = 32768;
constexpr auto kCodecs =
    "png,mjpeg,bmp,webp,tiff,gif,apng,h264,hevc,vp8,vp9,mpeg4,mpeg1video,mpeg2video,flv,h263,rawvideo,"
    "mp3,mp3float,mp2,mp2float,aac,aac_latm,flac,vorbis,opus,alac,pcm_u8,pcm_s8,pcm_s16le,pcm_s16be,"
    "pcm_s24le,pcm_s24be,pcm_s32le,pcm_s32be,pcm_f32le,pcm_f32be,pcm_f64le,pcm_f64be,pcm_alaw,pcm_mulaw";

const char* formats(std::string_view type) {
    if (type == "image_url")
        return "png_pipe,jpeg_pipe,bmp_pipe,webp_pipe,tiff_pipe,gif,apng";
    if (type == "video_url")
        return "avi,mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,mpeg,mpegts,flv";
    if (type == "input_audio")
        return "ogg,mp3,wav,flac,aac,aiff,mov,mp4,m4a,matroska,webm";
    throw std::invalid_argument("Unsupported media type");
}

void require_valid(bool ok, const char* message) {
    if (!ok)
        throw std::invalid_argument(message);
}

std::size_t frame_bytes(int width, int height) {
    require_valid(width > 0 && height > 0, "Invalid image dimensions");
    if (width > kMaxDimension || height > kMaxDimension || std::int64_t(width) * height > kMaxPixels)
        throw std::length_error("Image dimensions exceed the limit");
    return std::size_t(width) * height * 3;
}

std::errc interruption(const DecodeControl& control) {
    if (std::chrono::steady_clock::now() >= control.deadline)
        return std::errc::timed_out;
    if (control.cancelled && control.cancelled())
        return std::errc::operation_canceled;
    return {};
}

template <auto Free> struct AvDeleter {
    void operator()(auto* value) const noexcept { Free(&value); }
};

struct FreeIO {
    void operator()(AVIOContext* io) const noexcept {
        // FFmpeg may replace the original buffer during probing.
        av_freep(static_cast<void*>(&io->buffer));
        avio_context_free(&io);
    }
};

struct ProbeOptions {
    std::vector<AVDictionary*> streams;
    explicit ProbeOptions(unsigned count) : streams(count) {}
    ProbeOptions(const ProbeOptions&) = delete;
    ProbeOptions& operator=(const ProbeOptions&) = delete;
    ~ProbeOptions() {
        for (auto& options : streams)
            av_dict_free(&options);
    }
};

class Decoder {
    std::string_view bytes_;
    std::int64_t position_ = 0;
    const DecodeControl& control_;
    std::unique_ptr<AVIOContext, FreeIO> io_;
    std::unique_ptr<AVFormatContext, AvDeleter<avformat_close_input>> format_;
    std::unique_ptr<AVCodecContext, AvDeleter<avcodec_free_context>> codec_;
    int index_ = -1;

    static int interrupt(void* opaque) { return interruption(static_cast<Decoder*>(opaque)->control_) != std::errc{}; }

    static int read(void* opaque, std::uint8_t* buffer, int size) {
        if (interrupt(opaque))
            return AVERROR_EXIT;
        auto& self = *static_cast<Decoder*>(opaque);
        const auto remaining = self.bytes_.size() - static_cast<std::size_t>(self.position_);
        if (size <= 0 || !remaining)
            return AVERROR_EOF;
        const auto count = std::min(remaining, std::size_t(size));
        std::memcpy(buffer, self.bytes_.data() + self.position_, count);
        self.position_ += static_cast<int>(count);
        return static_cast<int>(count);
    }

    static std::int64_t seek(void* opaque, std::int64_t offset, int whence) {
        if (interrupt(opaque))
            return AVERROR_EXIT;
        auto& self = *static_cast<Decoder*>(opaque);
        const auto size = static_cast<std::int64_t>(self.bytes_.size());
        std::int64_t base = 0;
        switch (whence & ~AVSEEK_FORCE) {
        case AVSEEK_SIZE:
            return size;
        case SEEK_SET:
            break;
        case SEEK_CUR:
            base = self.position_;
            break;
        case SEEK_END:
            base = size;
            break;
        default:
            return AVERROR(EINVAL);
        }
        if (offset < -base || offset > size - base)
            return AVERROR(EINVAL);
        self.position_ = base + offset;
        return self.position_;
    }

    void open(const char* whitelist) {
        std::unique_ptr<std::uint8_t, decltype(&av_free)> buffer(static_cast<std::uint8_t*>(av_malloc(kAvioBufferSize)),
                                                                 av_free);
        if (!buffer)
            throw std::bad_alloc();
        io_.reset(avio_alloc_context(buffer.get(), kAvioBufferSize, 0, this, read, nullptr, seek));
        if (!io_)
            throw std::bad_alloc();
        std::ignore = buffer.release();
        format_.reset(avformat_alloc_context());
        if (!format_)
            throw std::bad_alloc();
        format_->pb = io_.get();
        format_->flags |= AVFMT_FLAG_CUSTOM_IO;
        format_->interrupt_callback = {interrupt, this};
        format_->io_open = [](AVFormatContext*, AVIOContext**, const char*, int, AVDictionary**) {
            return AVERROR(EPERM);
        };
        format_->protocol_whitelist = av_strdup("");
        format_->format_whitelist = av_strdup(whitelist);
        format_->codec_whitelist = av_strdup(kCodecs);
        if (!format_->protocol_whitelist || !format_->format_whitelist || !format_->codec_whitelist)
            throw std::bad_alloc();
        format_->probesize = 4LL * 1024 * 1024;
        format_->max_analyze_duration = 2LL * AV_TIME_BASE;
        format_->max_streams = 64;

        // avformat_open_input consumes the context and nulls it on failure.
        auto* format = format_.release();
        const int opened = avformat_open_input(&format, nullptr, nullptr, nullptr);
        format_.reset(format);
        control_.check();
        require_valid(opened >= 0, "Invalid or unsupported media container");

        ProbeOptions options(format_->nb_streams);
        for (auto& stream : options.streams) {
            if (av_dict_set_int(&stream, "max_pixels", kMaxPixels, 0) < 0 ||
                av_dict_set_int(&stream, "threads", 2, 0) < 0)
                throw std::bad_alloc();
        }
        const int probed = avformat_find_stream_info(format_.get(), options.streams.data());
        control_.check();
        require_valid(probed >= 0, "Invalid media stream");
    }

  public:
    Decoder(const EncodedInput& input, const DecodeControl& control) : bytes_(input.data), control_(control) {
        control.check();
        static const bool quiet = [] {
            av_log_set_level(AV_LOG_QUIET);
            return true;
        }();
        (void)quiet;
        require_valid(!bytes_.empty() && bytes_.size() <= std::size_t(std::numeric_limits<std::int64_t>::max()),
                      "Invalid media input");
        open(formats(input.type));
        const auto type = input.type == "input_audio" ? AVMEDIA_TYPE_AUDIO : AVMEDIA_TYPE_VIDEO;
        const AVCodec* codec = nullptr;
        index_ = av_find_best_stream(format_.get(), type, -1, -1, &codec, 0);
        require_valid(index_ >= 0 && codec && av_match_list(codec->name, kCodecs, ',') > 0, "Unsupported media codec");
        const auto* params = stream().codecpar;
        if (type == AVMEDIA_TYPE_VIDEO && params->width > 0 && params->height > 0)
            frame_bytes(params->width, params->height);
        codec_.reset(avcodec_alloc_context3(codec));
        if (!codec_)
            throw std::bad_alloc();
        require_valid(avcodec_parameters_to_context(codec_.get(), params) >= 0, "Invalid media codec parameters");
        codec_->thread_count = 2;
        codec_->max_pixels = kMaxPixels;
        require_valid(avcodec_open2(codec_.get(), codec, nullptr) >= 0, "Failed to open media decoder");
    }
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    const AVStream& stream() const { return *format_->streams[index_]; }

    template <typename Callback> void frames(Callback&& on_frame) {
        std::unique_ptr<AVPacket, AvDeleter<av_packet_free>> packet(av_packet_alloc());
        std::unique_ptr<AVFrame, AvDeleter<av_frame_free>> frame(av_frame_alloc());
        if (!packet || !frame)
            throw std::bad_alloc();
        for (;;) {
            control_.check();
            const int result = av_read_frame(format_.get(), packet.get());
            control_.check();
            const bool eof = result == AVERROR_EOF;
            require_valid(result >= 0 || eof, "Failed to read media packet");
            if (!eof && packet->stream_index != index_) {
                av_packet_unref(packet.get());
                continue;
            }
            const int sent = avcodec_send_packet(codec_.get(), eof ? nullptr : packet.get());
            av_packet_unref(packet.get());
            control_.check();
            require_valid(sent >= 0 || (eof && sent == AVERROR_EOF), "Media decoding failed");
            for (;;) {
                const int received = avcodec_receive_frame(codec_.get(), frame.get());
                control_.check();
                if (received == AVERROR(EAGAIN) || received == AVERROR_EOF)
                    break;
                require_valid(received >= 0, "Media decoding failed");
                if (!on_frame(*frame))
                    return;
                av_frame_unref(frame.get());
            }
            if (eof)
                return;
        }
    }
};

void decode_audio(Decoder& decoder, Input& output, std::size_t budget, const DecodeControl& control) {
    const auto limit = std::min(budget / sizeof(float), max_audio_samples);
    std::unique_ptr<SwrContext, AvDeleter<swr_free>> swr;
    std::vector<float> scratch;
    int rate = 0, channels = 0, format = AV_SAMPLE_FMT_NONE;

    const auto convert = [&](const std::uint8_t* const* src, int count) {
        control.check();
        const auto remaining = limit - output.data.size() / sizeof(float);
        if (src) {
            const auto capacity =
                av_rescale_rnd(swr_get_delay(swr.get(), rate) + count, kAudioSampleRate, rate, AV_ROUND_UP);
            require_valid(capacity > 0, "Invalid audio frame");
            if (static_cast<std::size_t>(capacity) > remaining)
                throw std::length_error("Decoded audio exceeds its limit");
            if (static_cast<std::size_t>(capacity) > scratch.size())
                scratch.resize(capacity);
        }
        std::uint8_t* planes[] = {reinterpret_cast<std::uint8_t*>(scratch.data())};
        const int produced = swr_convert(swr.get(), planes, static_cast<int>(scratch.size()), src, count);
        require_valid(produced >= 0, "Audio resampling failed");
        if (static_cast<std::size_t>(produced) > remaining)
            throw std::length_error("Decoded audio exceeds its limit");
        for (int i = 0; i < produced; ++i)
            require_valid(std::isfinite(scratch[i]), "Non-finite audio");
        output.data.append(reinterpret_cast<const char*>(scratch.data()), produced * sizeof(float));
        return produced;
    };

    decoder.frames([&](const AVFrame& frame) {
        require_valid(frame.sample_rate > 0 && frame.nb_samples > 0 && frame.format != AV_SAMPLE_FMT_NONE &&
                          av_channel_layout_check(&frame.ch_layout),
                      "Invalid audio stream");
        if (!swr) {
            rate = frame.sample_rate;
            channels = frame.ch_layout.nb_channels;
            format = frame.format;
            const AVChannelLayout mono = AV_CHANNEL_LAYOUT_MONO;
            SwrContext* context = nullptr;
            const int result =
                swr_alloc_set_opts2(&context, &mono, AV_SAMPLE_FMT_FLT, kAudioSampleRate, &frame.ch_layout,
                                    static_cast<AVSampleFormat>(format), rate, 0, nullptr);
            swr.reset(context);
            require_valid(result >= 0 && swr && av_opt_set_double(swr.get(), "rematrix_maxval", 1.0, 0) >= 0 &&
                              swr_init(swr.get()) >= 0,
                          "Failed to initialize audio resampler");
        }
        require_valid(rate == frame.sample_rate && channels == frame.ch_layout.nb_channels && format == frame.format,
                      "Audio format changed within stream");
        convert(frame.extended_data, frame.nb_samples);
        return true;
    });
    while (swr && convert(nullptr, 0) > 0) {
        // Flush delayed samples using the existing scratch buffer.
    }
    require_valid(!output.data.empty(), "Incomplete audio");
}

using Scaler = std::unique_ptr<SwsContext, AvDeleter<sws_free_context>>;

void append_rgb(Scaler& scaler, Input& output, const AVFrame& frame, std::size_t budget) {
    require_valid(frame.format != AV_PIX_FMT_NONE, "Invalid video frame");
    frame_bytes(frame.width, frame.height);
    if (!output.width) {
        output.width = frame.width;
        output.height = frame.height;
    }
    const auto size = frame_bytes(output.width, output.height);
    const auto offset = output.data.size();
    if (size > budget - offset)
        throw std::length_error("Decoded video or image exceeds its limit");
    scaler.reset(sws_getCachedContext(scaler.release(), frame.width, frame.height,
                                      static_cast<AVPixelFormat>(frame.format), output.width, output.height,
                                      AV_PIX_FMT_RGB24, SWS_BILINEAR, nullptr, nullptr, nullptr));
    require_valid(scaler != nullptr, "Failed to initialize pixel converter");
    output.data.resize(offset + size);
    std::uint8_t* planes[4] = {reinterpret_cast<std::uint8_t*>(output.data.data()) + offset};
    const int stride[4] = {output.width * 3};
    require_valid(sws_scale(scaler.get(), frame.data, frame.linesize, 0, frame.height, planes, stride) == output.height,
                  "Failed to convert frame pixels");
}

void decode_video(const EncodedInput& input, Input& output, std::size_t budget, const DecodeControl& control,
                  VideoSampling sampling) {
    require_valid(sampling != VideoSampling::none, "Video sampling is required");
    std::vector<double> times;
    Scaler scaler;
    {
        Decoder decoder(input, control);
        const auto& stream = decoder.stream();
        const auto rate = stream.avg_frame_rate.num > 0 && stream.avg_frame_rate.den > 0 ? stream.avg_frame_rate
                                                                                         : stream.r_frame_rate;
        require_valid(rate.num > 0 && rate.den > 0, "Invalid frame rate");
        output.fps = av_q2d(rate);
        const double time_base = av_q2d(stream.time_base);
        double start = 0;
        bool have_start = false;
        int index = 0;
        decoder.frames([&](const AVFrame& frame) {
            if (index >= kMaxProbedFrames)
                throw std::length_error("Video exceeds maximum frame count");
            double timestamp = index / output.fps;
            if (frame.best_effort_timestamp != AV_NOPTS_VALUE && std::isfinite(time_base) && time_base > 0) {
                const double seconds = static_cast<double>(frame.best_effort_timestamp) * time_base;
                if (!have_start) {
                    start = seconds - timestamp;
                    have_start = true;
                }
                timestamp = seconds - start;
            }
            require_valid(std::isfinite(timestamp) && timestamp >= 0, "Invalid video timestamps");
            if (!index) {
                output.width = frame.width;
                output.height = frame.height;
                if (frame_bytes(frame.width, frame.height) > budget)
                    throw std::length_error("Decoded video exceeds its limit");
            }
            const int current = index++;
            if (sampling != VideoSampling::minicpm) {
                times.push_back(timestamp);
                return true;
            }
            if (!output.timestamps.empty() && timestamp < output.timestamps.back() + 1)
                return true;
            append_rgb(scaler, output, frame, budget);
            output.indices.push_back(current);
            output.timestamps.push_back(timestamp);
            return output.indices.size() < 64;
        });
        require_valid(index > 0, "Incomplete video");
    }
    if (sampling == VideoSampling::minicpm)
        return;

    // Grid processors sample both endpoints, so the exact frame count is needed first.
    output.indices = grid_frames(sampling, times.size(), output.fps);
    const auto size = frame_bytes(output.width, output.height);
    if (output.indices.size() > budget / size)
        throw std::length_error("Decoded video exceeds its limit");
    output.data.reserve(output.indices.size() * size);
    Decoder decoder(input, control);
    int index = 0;
    decoder.frames([&](const AVFrame& frame) {
        if (index == output.indices[output.timestamps.size()]) {
            append_rgb(scaler, output, frame, budget);
            output.timestamps.push_back(times[index]);
        }
        ++index;
        return output.timestamps.size() < output.indices.size();
    });
    require_valid(output.timestamps.size() == output.indices.size(), "Incomplete video");
}

} // namespace

void DecodeControl::check() const {
    if (const auto reason = interruption(*this); reason != std::errc{})
        throw std::system_error(std::make_error_code(reason), "Media decoding interrupted");
}

Input decode_encoded(const EncodedInput& input, std::size_t budget, const DecodeControl& control,
                     VideoSampling sampling) {
    Input output;
    output.type = input.type;
    budget = std::min(budget, max_decoded_bytes);
    if (input.type == "video_url") {
        decode_video(input, output, budget, control, sampling);
    } else {
        Decoder decoder(input, control);
        if (input.type == "input_audio") {
            decode_audio(decoder, output, budget, control);
        } else {
            Scaler scaler;
            decoder.frames([&](const AVFrame& frame) {
                append_rgb(scaler, output, frame, budget);
                return false;
            });
            require_valid(!output.data.empty(), "Incomplete image");
            output.fps = 1;
            output.indices = {0};
            output.timestamps = {0};
        }
    }
    control.check();
    return output;
}

} // namespace tyloi::media
