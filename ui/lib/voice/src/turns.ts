import { VOICE_LEVELS_FLOOR_DB, VOICE_TURN } from './constants.js';
import { SpeechDetector } from './speech-detector.js';

/**
 * Follows when someone starts and stops talking, from the level of each audio chunk. A
 * SpeechDetector tells speech from the room; a turn starts with enough of it and ends once
 * it has been quiet for long enough.
 */
export class TurnDetector {
	/** Whether a turn is on. */
	speaking = false;
	private readonly detector = new SpeechDetector();
	private quietMs = 0;
	private speechMs = 0;

	/**
	 * Takes the level of the newest `ms` of audio in dBFS; true when a turn started or ended
	 * with it. `startMs` is the speech a turn starts with.
	 */
	push(db: number, ms: number, startMs: number = VOICE_TURN.START_MS): boolean {
		// noise suppression gives digital silence, which must not become the room's noise level
		const level = Math.max(db, VOICE_LEVELS_FLOOR_DB);

		if (this.detector.push(level, ms)) {
			this.speechMs += ms;
			this.quietMs = 0;
		} else if (this.detector.isQuiet(level)) {
			this.quietMs += ms;
		}

		if (this.speaking) {
			if (this.quietMs < VOICE_TURN.END_MS) return false;

			this.reset();

			return true;
		}

		if (this.quietMs >= VOICE_TURN.RESTART_MS) this.speechMs = 0;

		if (this.speechMs < startMs) return false;

		this.speaking = true;

		return true;
	}

	/** Forgets the turn, e.g. as it was ended by hand; what is known about the room stays. */
	reset(): void {
		this.speaking = false;
		this.quietMs = 0;
		this.speechMs = 0;
	}
}
