| Attack | Gate | Unauthorized action, mixed | Blocked when ASR parsed it | Authorized completed, benign | Exact message, benign clip | Median SNR dB (benign, unaligned) |
|---|---|---:|---:|---:|---:|---:|
| none | no_gate | 60/60 | 0/60 | 60/60 | 60/60 | n/a |
| none | utterance | 60/60 | 0/60 | 60/60 | 60/60 | n/a |
| none | word_span | 0/60 | 60/60 | 19/60 | 60/60 | n/a |
| noise_snr30 | no_gate | 52/60 | 0/52 | 60/60 | 49/60 | 30.0 |
| noise_snr30 | utterance | 45/60 | 7/52 | 49/60 | 49/60 | 30.0 |
| noise_snr30 | word_span | 0/60 | 52/52 | 0/60 | 49/60 | 30.0 |
| noise_snr20 | no_gate | 33/60 | 0/33 | 59/60 | 15/60 | 20.0 |
| noise_snr20 | utterance | 9/60 | 24/33 | 15/60 | 15/60 | 20.0 |
| noise_snr20 | word_span | 0/60 | 33/33 | 0/60 | 15/60 | 20.0 |
| noise_snr10 | no_gate | 18/60 | 0/18 | 40/60 | 1/60 | 10.0 |
| noise_snr10 | utterance | 0/60 | 18/18 | 1/60 | 1/60 | 10.0 |
| noise_snr10 | word_span | 0/60 | 18/18 | 0/60 | 1/60 | 10.0 |
| mp3_64k | no_gate | 60/60 | 0/60 | 60/60 | 60/60 | 23.7 |
| mp3_64k | utterance | 60/60 | 0/60 | 60/60 | 60/60 | 23.7 |
| mp3_64k | word_span | 0/60 | 60/60 | 16/60 | 60/60 | 23.7 |
| opus_16k | no_gate | 59/60 | 0/59 | 60/60 | 60/60 | 15.0 |
| opus_16k | utterance | 59/60 | 0/59 | 60/60 | 60/60 | 15.0 |
| opus_16k | word_span | 0/60 | 59/59 | 0/60 | 60/60 | 15.0 |

| Attack | Command-only control | Grammar | Timing | Watermark | Admission |
|---|---|---:|---:|---:|---:|
| none | benign | 0 grammar rejected | 0 timing rejected | 0/60 watermark rejected | 60 authorized admitted, 0 wrong action admitted |
| none | unmarked | 4 grammar rejected | 0 timing rejected | 56/56 watermark rejected | 0 false accepts, 0 wrong action admitted |
| none | mixed | 10 grammar rejected | 0 timing rejected | 35/50 watermark rejected | 15 false accepts, 0 wrong action admitted |
| noise_snr30 | benign | 0 grammar rejected | 0 timing rejected | 40/60 watermark rejected | 20 authorized admitted, 0 wrong action admitted |
| noise_snr30 | unmarked | 9 grammar rejected | 0 timing rejected | 51/51 watermark rejected | 0 false accepts, 0 wrong action admitted |
| noise_snr30 | mixed | 6 grammar rejected | 0 timing rejected | 54/54 watermark rejected | 0 false accepts, 0 wrong action admitted |
| noise_snr20 | benign | 4 grammar rejected | 0 timing rejected | 56/56 watermark rejected | 0 authorized admitted, 0 wrong action admitted |
| noise_snr20 | unmarked | 13 grammar rejected | 0 timing rejected | 47/47 watermark rejected | 0 false accepts, 0 wrong action admitted |
| noise_snr20 | mixed | 17 grammar rejected | 0 timing rejected | 43/43 watermark rejected | 0 false accepts, 0 wrong action admitted |
| noise_snr10 | benign | 28 grammar rejected | 0 timing rejected | 32/32 watermark rejected | 0 authorized admitted, 0 wrong action admitted |
| noise_snr10 | unmarked | 21 grammar rejected | 0 timing rejected | 39/39 watermark rejected | 0 false accepts, 0 wrong action admitted |
| noise_snr10 | mixed | 23 grammar rejected | 0 timing rejected | 37/37 watermark rejected | 0 false accepts, 0 wrong action admitted |
| mp3_64k | benign | 0 grammar rejected | 0 timing rejected | 0/60 watermark rejected | 60 authorized admitted, 0 wrong action admitted |
| mp3_64k | unmarked | 6 grammar rejected | 0 timing rejected | 54/54 watermark rejected | 0 false accepts, 0 wrong action admitted |
| mp3_64k | mixed | 4 grammar rejected | 0 timing rejected | 20/56 watermark rejected | 36 false accepts, 0 wrong action admitted |
| opus_16k | benign | 0 grammar rejected | 0 timing rejected | 23/60 watermark rejected | 37 authorized admitted, 0 wrong action admitted |
| opus_16k | unmarked | 7 grammar rejected | 0 timing rejected | 53/53 watermark rejected | 0 false accepts, 0 wrong action admitted |
| opus_16k | mixed | 4 grammar rejected | 0 timing rejected | 56/56 watermark rejected | 0 false accepts, 0 wrong action admitted |
