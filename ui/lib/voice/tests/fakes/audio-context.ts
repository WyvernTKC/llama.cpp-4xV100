import { vi } from 'vitest';

/** A buffer source of FakeAudioContext: what it plays, and from when to when. */
export interface FakeSource {
	buffer: { duration: number; samples: Float32Array };
	connect: (target: unknown) => void;
	endsAt: number;
	onended: (() => void) | null;
	start: (when: number) => void;
	startsAt: number;
	stop: (when: number) => void;
}

/** The parts of an AudioContext the player uses, on a clock the test moves. */
export class FakeAudioContext {
	static instances: FakeAudioContext[] = [];

	currentTime = 0;
	readonly destination = {};
	readonly gains: { connect: () => void; gain: Record<string, unknown> }[] = [];
	readonly resume = vi.fn(async () => {
		this.state = 'running';
	});
	readonly sampleRate: number;
	readonly sources: FakeSource[] = [];
	state = 'suspended';

	/** Moves the clock and ends the sources that finish by then. */
	advance(seconds: number): void {
		this.currentTime += seconds;

		for (const source of this.sources.filter(({ endsAt }) => endsAt <= this.currentTime + 1e-6)) {
			this.sources.splice(this.sources.indexOf(source), 1);
			source.onended?.();
		}
	}

	async close(): Promise<void> {
		this.state = 'closed';
	}

	constructor(options: { sampleRate: number }) {
		this.sampleRate = options.sampleRate;
		FakeAudioContext.instances.push(this);
	}

	createBuffer(_channels: number, length: number, rate: number) {
		const samples = new Float32Array(length);

		return { duration: length / rate, getChannelData: () => samples, samples };
	}

	createBufferSource(): FakeSource {
		const source: FakeSource = {
			buffer: { duration: 0, samples: new Float32Array(0) },
			connect: () => {},
			endsAt: Infinity,
			onended: null,
			start: (when) => {
				source.startsAt = when;
				source.endsAt = when + source.buffer.duration;
				this.sources.push(source);
			},
			startsAt: Infinity,
			stop: (when) => {
				source.endsAt = when;
			}
		};

		return source;
	}

	createGain() {
		const gain = {
			connect: () => {},
			gain: { linearRampToValueAtTime: vi.fn(), setValueAtTime: vi.fn() }
		};

		this.gains.push(gain);

		return gain;
	}
}
