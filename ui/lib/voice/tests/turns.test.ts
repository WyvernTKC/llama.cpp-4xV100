// Guards how a conversation finds the speaker's turns: enough speech starts one, a short
// noise does not, a breath does not end it, and digital silence does not turn the room's
// noise into speech.

import { TurnDetector } from '../src/turns.js';
import { describe, expect, it } from 'vitest';

const ROOM = -55;
const SPEECH = -25;

/** Holds one level for `ms`, in 100 ms chunks; the time after which the turn changed, or null. */
function hold(turns: TurnDetector, db: number, ms: number, startMs?: number): number | null {
	let changedAt: number | null = null;

	for (let t = 100; t <= ms; t += 100) {
		if (turns.push(db, 100, startMs)) changedAt ??= t;
	}

	return changedAt;
}

describe('TurnDetector', () => {
	it('starts with speech and ends with a pause', () => {
		const turns = new TurnDetector();

		expect(hold(turns, ROOM, 500)).toBeNull();
		expect(hold(turns, SPEECH, 1000)).toBe(200);
		expect(turns.speaking).toBe(true);
		expect(hold(turns, ROOM, 1500)).toBe(900);
		expect(turns.speaking).toBe(false);
	});

	it('goes on through a breath between words', () => {
		const turns = new TurnDetector();

		hold(turns, ROOM, 500);
		hold(turns, SPEECH, 500);

		expect(hold(turns, ROOM, 800)).toBeNull();
		expect(hold(turns, SPEECH, 500)).toBeNull();
		expect(turns.speaking).toBe(true);
	});

	it('takes knocks apart from each other as noise', () => {
		const turns = new TurnDetector();

		hold(turns, ROOM, 500);

		for (let i = 0; i < 5; i++) {
			expect(hold(turns, SPEECH, 100)).toBeNull();
			expect(hold(turns, ROOM, 300)).toBeNull();
		}
	});

	it('asks for more speech where told to', () => {
		const turns = new TurnDetector();

		hold(turns, ROOM, 500);

		expect(hold(turns, SPEECH, 1000, 300)).toBe(300);
	});

	it('does not hear the room as speech after digital silence', () => {
		const turns = new TurnDetector();

		hold(turns, -120, 1000);

		expect(hold(turns, ROOM, 1000)).toBeNull();
	});

	it('starts over after reset, still knowing the room', () => {
		const turns = new TurnDetector();

		hold(turns, ROOM, 500);
		hold(turns, SPEECH, 500);
		turns.reset();

		expect(turns.speaking).toBe(false);
		expect(hold(turns, SPEECH, 500)).toBe(200);
	});
});
