// Guards the playback of streamed speech: chunks play back to back, a late one waits for a
// new lead instead of overlapping, and a stop drops what was not heard and counts only what was.

import { VOICE_PLAYER } from '../src/constants.js';
import { PcmPlayer } from '../src/player.js';
import { FakeAudioContext } from './fakes/audio-context.js';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

const LEAD = VOICE_PLAYER.LEAD_MS / 1000;
const RATE = 24_000;
const second = () => new Int16Array(RATE);

function setup() {
	const onPlaying = vi.fn();
	const player = new PcmPlayer({ onPlaying, sampleRate: RATE });

	return { context: FakeAudioContext.instances.at(-1)!, onPlaying, player };
}

beforeEach(() => {
	vi.stubGlobal('AudioContext', FakeAudioContext);
});

afterEach(() => {
	FakeAudioContext.instances = [];
	vi.unstubAllGlobals();
});

describe('PcmPlayer', () => {
	it('runs at the rate of the audio and wakes a suspended context', () => {
		const { context } = setup();

		expect(context.sampleRate).toBe(RATE);
		expect(context.resume).toHaveBeenCalled();
	});

	it('plays chunks back to back after the lead', () => {
		const { context, onPlaying, player } = setup();

		player.play(Int16Array.from([0, 16_384, -32_768]));
		player.play(second());

		const [first, next] = context.sources;

		expect(Array.from(first.buffer.samples)).toEqual([0, 0.5, -1]);
		expect(first.startsAt).toBeCloseTo(LEAD);
		expect(next.startsAt).toBeCloseTo(first.endsAt);
		expect(onPlaying.mock.calls).toEqual([[true]]);

		context.advance(LEAD + 1.1);
		expect(onPlaying.mock.calls).toEqual([[true], [false]]);
		expect(player.playing).toBe(false);
	});

	it('waits for a new lead when a chunk comes after the sound ran out', () => {
		const { context, player } = setup();

		player.play(second());
		context.advance(2);
		player.play(second());

		expect(context.sources[0].startsAt).toBeCloseTo(2 + LEAD);
	});

	it('tells how much was heard', () => {
		const { context, player } = setup();

		player.play(second());
		player.play(second());
		expect(player.playedMs).toBeCloseTo(0);
		expect(player.queuedMs).toBeCloseTo(2000);

		context.advance(LEAD);
		expect(player.playedMs).toBeCloseTo(0);
		context.advance(0.5);
		expect(player.playedMs).toBeCloseTo(500);
		context.advance(5);
		expect(player.playedMs).toBeCloseTo(2000);
	});

	it('stops at once, counts what was heard, and plays what comes next', () => {
		const { context, onPlaying, player } = setup();

		player.play(second());
		player.play(second());
		context.advance(LEAD + 0.5);
		player.stop();

		expect(player.playing).toBe(false);
		expect(onPlaying).toHaveBeenLastCalledWith(false);
		expect(player.playedMs).toBeCloseTo(500);
		expect(player.queuedMs).toBeCloseTo(500);
		expect(context.sources.every(({ endsAt }) => endsAt < LEAD + 0.55)).toBe(true);

		// a new output: the old one fades with the old sound
		player.play(second());
		expect(context.gains).toHaveLength(2);
		context.advance(0.1);
		expect(player.playing).toBe(true);
		expect(onPlaying).toHaveBeenCalledTimes(3);
	});
});
