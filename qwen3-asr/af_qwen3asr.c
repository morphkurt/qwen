/*
 * Qwen3-ASR speech-recognition audio filter.
 *
 * Buffers incoming 16 kHz mono float PCM into fixed windows, transcribes each
 * window with the pure-CPU Qwen3-ASR engine (qwen3_asr.c / libqwen3asr), and
 * attaches the text to the frame metadata (lavfi.qwen3asr.text), optionally also
 * writing text/SRT to a destination. Modeled on libavfilter/af_whisper.c.
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or modify it under the
 * terms of the GNU Lesser General Public License as published by the Free
 * Software Foundation; either version 2.1 of the License, or (at your option)
 * any later version.
 */

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "libavutil/avutil.h"
#include "libavutil/opt.h"
#include "libavutil/channel_layout.h"
#include "libavutil/samplefmt.h"
#include "libavutil/mem.h"
#include "libavutil/avstring.h"
#include "libavutil/internal.h"
#include "libavformat/avio.h"
#include "libavfilter/avfilter.h"
#include "libavfilter/audio.h"
#include "filters.h"
#include "formats.h"

#include "qwen3_asr.h"

#define QWEN3ASR_SAMPLE_RATE 16000
#define TEXT_CAP (1 << 16)

typedef struct Qwen3AsrContext {
    const AVClass *class;
    char *model_path;
    char *destination;
    char *format;
    int64_t queue;               // window size (microseconds, AV_OPT_TYPE_DURATION)

    Qwen3Asr *asr;
    char *text;                  // transcript scratch

    float *audio_buffer;
    int buffer_cap;              // samples
    int buffer_fill;             // samples
    int64_t buffer_start_ms;

    int eof;
    int64_t next_pts;
    AVIOContext *avio_context;
    int index;
} Qwen3AsrContext;

static av_cold int init(AVFilterContext *ctx)
{
    Qwen3AsrContext *s = ctx->priv;

    if (!s->model_path) {
        av_log(ctx, AV_LOG_ERROR, "No model path specified. Use the 'model' option.\n");
        return AVERROR(EINVAL);
    }

    // The ffmpeg CLI builds the filtergraph, then rebuilds it once the real input
    // format is known, so init() runs on a throwaway context too. Defer the heavy
    // model load to first use (run_transcription) so it happens once, in the
    // instance that actually processes audio.

    s->buffer_cap = av_rescale(s->queue, QWEN3ASR_SAMPLE_RATE, AV_TIME_BASE);
    s->audio_buffer = av_malloc_array(s->buffer_cap, sizeof(*s->audio_buffer));
    if (!s->audio_buffer)
        return AVERROR(ENOMEM);

    s->next_pts = AV_NOPTS_VALUE;

    if (s->destination && strcmp("", s->destination)) {
        const char *dst = !strcmp("-", s->destination) ? "pipe:1" : s->destination;
        int ret = avio_open(&s->avio_context, dst, AVIO_FLAG_WRITE);
        if (ret < 0) {
            av_log(ctx, AV_LOG_ERROR, "Could not open %s: %s\n", s->destination, av_err2str(ret));
            return ret;
        }
    }

    av_log(ctx, AV_LOG_INFO, "Qwen3-ASR filter initialized: model %s, window %" PRId64 " ms\n",
           s->model_path, s->queue / 1000);
    return 0;
}

static av_cold void uninit(AVFilterContext *ctx)
{
    Qwen3AsrContext *s = ctx->priv;
    if (s->asr)
        qwen3asr_free(s->asr);
    av_freep(&s->audio_buffer);
    av_freep(&s->text);
    if (s->avio_context)
        avio_closep(&s->avio_context);
}

static void run_transcription(AVFilterContext *ctx, AVFrame *frame, int samples)
{
    Qwen3AsrContext *s = ctx->priv;
    samples = FFMAX(0, FFMIN(samples, s->buffer_fill));
    if (samples == 0)
        return;

    if (!s->asr) {   // lazy load: once, in the instance that actually runs
        s->asr = qwen3asr_load(s->model_path, 0, 0);   // 0 threads => all performance cores
        if (!s->asr) {
            av_log(ctx, AV_LOG_ERROR, "Failed to load Qwen3-ASR model: %s\n", s->model_path);
            return;
        }
        s->text = av_malloc(TEXT_CAP);
        if (!s->text)
            return;
    }

    const int64_t start_ms = s->buffer_start_ms;
    const float duration = (float) samples / QWEN3ASR_SAMPLE_RATE;

    av_log(ctx, AV_LOG_INFO, "transcribing %d samples (%.2f s) at %" PRId64 " ms\n",
           samples, duration, start_ms);

    int n = qwen3asr_transcribe(s->asr, s->audio_buffer, samples, 0, s->text, TEXT_CAP);
    char *text = s->text;
    while (n > 0 && *text == ' ') { text++; n--; }

    if (n > 0 && *text) {
        if (frame) {
            av_dict_set(&frame->metadata, "lavfi.qwen3asr.text", text, 0);
            av_dict_set(&frame->metadata, "lavfi.qwen3asr.duration",
                        av_asprintf("%f", duration), AV_DICT_DONT_STRDUP_VAL);
        }
        if (s->avio_context) {
            const int64_t t0 = start_ms, t1 = start_ms + (int64_t)(duration * 1000);
            char *buf;
            if (!av_strcasecmp(s->format, "srt")) {
                buf = av_asprintf(
                    "%d\n%02" PRId64 ":%02" PRId64 ":%02" PRId64 ",%03" PRId64
                    " --> %02" PRId64 ":%02" PRId64 ":%02" PRId64 ",%03" PRId64 "\n%s\n\n",
                    ++s->index,
                    t0 / 3600000, (t0 / 60000) % 60, (t0 / 1000) % 60, t0 % 1000,
                    t1 / 3600000, (t1 / 60000) % 60, (t1 / 1000) % 60, t1 % 1000, text);
            } else if (!av_strcasecmp(s->format, "json")) {
                buf = av_asprintf("{\"start\":%" PRId64 ",\"end\":%" PRId64 ",\"text\":\"%s\"}\n",
                                  t0, t1, text);
            } else {
                buf = av_asprintf("%s\n", text);
            }
            if (buf) {
                avio_write(s->avio_context, buf, strlen(buf));
                avio_flush(s->avio_context);   // stream each window out immediately
                av_freep(&buf);
            }
        }
    }

    if (s->buffer_fill > samples) {
        memmove(s->audio_buffer, s->audio_buffer + samples,
                (s->buffer_fill - samples) * sizeof(*s->audio_buffer));
        s->buffer_start_ms += (int64_t)(duration * 1000);
    }
    s->buffer_fill -= samples;
}

static int filter_frame(AVFilterLink *inlink, AVFrame *frame)
{
    AVFilterContext *ctx = inlink->dst;
    Qwen3AsrContext *s = ctx->priv;
    AVFilterLink *outlink = ctx->outputs[0];
    const int samples = frame->nb_samples;
    const float *in = (const float *) frame->data[0];

    if (s->buffer_fill + samples > s->buffer_cap)
        run_transcription(ctx, frame, s->buffer_fill);

    if (!s->buffer_fill)
        s->buffer_start_ms = av_rescale_q(frame->pts, (AVRational){1000, 1},
                                          (AVRational){inlink->time_base.den, inlink->time_base.num});

    int n = FFMIN(samples, s->buffer_cap - s->buffer_fill);
    memcpy(s->audio_buffer + s->buffer_fill, in, n * sizeof(*s->audio_buffer));
    s->buffer_fill += n;

    if (s->buffer_fill >= s->buffer_cap)
        run_transcription(ctx, frame, s->buffer_fill);

    s->next_pts = frame->pts + av_rescale_q(samples, (AVRational){1, inlink->sample_rate}, inlink->time_base);
    return ff_filter_frame(outlink, frame);
}

static int push_last_frame(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    Qwen3AsrContext *s = ctx->priv;
    AVFrame *frame;

    if (ctx->is_disabled || s->buffer_fill == 0)
        return 0;
    frame = ff_get_audio_buffer(outlink, 1);
    if (!frame)
        return AVERROR(ENOMEM);
    av_samples_set_silence(frame->extended_data, 0, 1, frame->ch_layout.nb_channels, frame->format);
    frame->pts = s->next_pts;
    if (s->next_pts != AV_NOPTS_VALUE)
        s->next_pts += av_rescale_q(1, (AVRational){1, outlink->sample_rate}, outlink->time_base);

    run_transcription(ctx, frame, s->buffer_fill);
    return ff_filter_frame(outlink, frame);
}

static int activate(AVFilterContext *ctx)
{
    AVFilterLink *inlink = ctx->inputs[0];
    AVFilterLink *outlink = ctx->outputs[0];
    Qwen3AsrContext *s = ctx->priv;
    int64_t pts;
    int status;

    FF_FILTER_FORWARD_STATUS_BACK(outlink, inlink);

    if (!s->eof && ff_inlink_queued_frames(inlink)) {
        AVFrame *frame = NULL;
        int ret = ff_inlink_consume_frame(inlink, &frame);
        if (ret < 0)
            return ret;
        if (ret > 0)
            return filter_frame(inlink, frame);
    }

    if (!s->eof && ff_inlink_acknowledge_status(inlink, &status, &pts))
        s->eof = status == AVERROR_EOF;

    if (s->eof) {
        push_last_frame(outlink);
        ff_outlink_set_status(outlink, AVERROR_EOF, s->next_pts);
        return 0;
    }

    FF_FILTER_FORWARD_WANTED(outlink, inlink);
    return FFERROR_NOT_READY;
}

static int query_formats(const AVFilterContext *ctx,
                         AVFilterFormatsConfig **cfg_in,
                         AVFilterFormatsConfig **cfg_out)
{
    static const enum AVSampleFormat sample_fmts[] = { AV_SAMPLE_FMT_FLT, AV_SAMPLE_FMT_NONE };
    AVChannelLayout chlayouts[] = { FF_COUNT2LAYOUT(1), { 0 } };
    int sample_rates[] = { QWEN3ASR_SAMPLE_RATE, -1 };
    int ret;

    if ((ret = ff_set_sample_formats_from_list2(ctx, cfg_in, cfg_out, sample_fmts)) < 0)
        return ret;
    if ((ret = ff_set_common_channel_layouts_from_list2(ctx, cfg_in, cfg_out, chlayouts)) < 0)
        return ret;
    return ff_set_common_samplerates_from_list2(ctx, cfg_in, cfg_out, sample_rates);
}

#define OFFSET(x) offsetof(Qwen3AsrContext, x)
#define FLAGS AV_OPT_FLAG_AUDIO_PARAM | AV_OPT_FLAG_FILTERING_PARAM
#define HOURS 3600000000

static const AVOption qwen3asr_options[] = {
    { "model", "Path to the Qwen3-ASR .bin model", OFFSET(model_path), AV_OPT_TYPE_STRING, .flags = FLAGS },
    { "queue", "Transcription window size", OFFSET(queue), AV_OPT_TYPE_DURATION, {.i64 = 10000000}, 1000000, HOURS, .flags = FLAGS },
    { "destination", "Output file for the transcript ('-' for stdout)", OFFSET(destination), AV_OPT_TYPE_STRING, {.str = ""}, .flags = FLAGS },
    { "format", "Transcript format (text|srt|json)", OFFSET(format), AV_OPT_TYPE_STRING, {.str = "text"}, .flags = FLAGS },
    { NULL }
};

static const AVClass qwen3asr_class = {
    .class_name = "qwen3asr",
    .item_name  = av_default_item_name,
    .option     = qwen3asr_options,
    .version    = LIBAVUTIL_VERSION_INT,
};

const FFFilter ff_af_qwen3asr = {
    .p.name        = "qwen3asr",
    .p.description = NULL_IF_CONFIG_SMALL("Transcribe audio using the Qwen3-ASR CPU engine."),
    .p.priv_class  = &qwen3asr_class,
    .p.flags       = AVFILTER_FLAG_METADATA_ONLY,
    .init          = init,
    .uninit        = uninit,
    .activate      = activate,
    .priv_size     = sizeof(Qwen3AsrContext),
    FILTER_INPUTS(ff_audio_default_filterpad),
    FILTER_OUTPUTS(ff_audio_default_filterpad),
    FILTER_QUERY_FUNC2(query_formats),
};
