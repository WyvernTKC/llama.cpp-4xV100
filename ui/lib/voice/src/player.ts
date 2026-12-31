import { VOICE_AUDIO_CONTEXT_STATE, VOICE_PLAYER } from './constants.js';
import { pcm16ToFloat } from './pcm.js';

export interface PcmPlayerOptions {
	/** Told when sound starts, and when the last of it has played or was stopped */
	onPlaying?: (playing: boolean) => void;
	sampleRate: number;
}

/**
 * Plays PCM16 mono chunks as they arrive, each right after the one before. The context runs
 * at the rate of the audio: resampling every chunk on its own would click at the seams.
 */
export class PcmPlayer {
	private readonly context: AudioContext;
	// context times between which the queued audio plays without a gap
	private endsAt = 0;
	private readonly options: PcmPlayerOptions;
	private output: GainNode;
	private readonly sources = new Set<AudioBufferSourceNode>();
	private startsAt = 0;
	private totalMs = 0;

	/** Length of the audio heard so far. */
	get playedMs(): number {
		const left = this.endsAt - Math.max(this.context.currentTime, this.startsAt);

		return this.totalMs - Math.max(0, left) * 1000;
	}

	get playing(): boolean {
		return this.sources.size > 0;
	}

	/** Length of the audio heard so far and still to come. */
	get queuedMs(): number {
		return this.totalMs;
	}

	close(): void {
		this.stop();

		if (this.context.state !== VOICE_AUDIO_CONTEXT_STATE.CLOSED)
			this.context.close().catch(() => {});
	}

	constructor(options: PcmPlayerOptions) {
		this.options = options;
		this.context = new AudioContext({ sampleRate: options.sampleRate });
		this.output = this.createOutput();

		if (this.context.state === VOICE_AUDIO_CONTEXT_STATE.SUSPENDED)
			this.context.resume().catch(() => {});
	}

	/** Queues the next chunk. */
	play(samples: Int16Array): void {
		if (samples.length === 0) return;

		const buffer = this.context.createBuffer(1, samples.length, this.options.sampleRate);
		const source = this.context.createBufferSource();

		buffer.getChannelData(0).set(pcm16ToFloat(samples));
		source.buffer = buffer;
		source.connect(this.output);

		if (this.endsAt <= this.context.currentTime) {
			this.startsAt = this.context.currentTime + VOICE_PLAYER.LEAD_MS / 1000;
			this.endsAt = this.startsAt;
		}

		source.start(this.endsAt);
		this.endsAt += buffer.duration;
		this.totalMs += buffer.duration * 1000;

		const started = !this.playing;

		this.sources.add(source);
		source.onended = () => {
			this.sources.delete(source);

			if (!this.playing) this.options.onPlaying?.(false);
		};

		if (started) this.options.onPlaying?.(true);
	}

	/** Drops what has not been heard yet. */
	stop(): void {
		if (!this.playing) return;

		const silentAt = this.context.currentTime + VOICE_PLAYER.FADE_MS / 1000;

		this.totalMs = this.playedMs;
		this.startsAt = 0;
		this.endsAt = 0;

		this.output.gain.setValueAtTime(1, this.context.currentTime);
		this.output.gain.linearRampToValueAtTime(0, silentAt);
		this.output = this.createOutput();

		for (const source of this.sources) {
			source.onended = null;
			source.stop(silentAt);
		}

		this.sources.clear();
		this.options.onPlaying?.(false);
	}

	private createOutput(): GainNode {
		const output = this.context.createGain();

		output.connect(this.context.destination);

		return output;
	}
}
