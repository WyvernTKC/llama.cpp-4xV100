import type { VoiceCapture } from './capture.js';
import type { VoiceConversationState } from './enums.js';

/** Voice engine types. */

/** A finished recording, ready to send and to draw. */
export interface VoiceClip {
	/** WAV, 16-bit PCM, mono */
	blob: Blob;
	durationMs: number;
	/** Normalised 0..1, fixed count, for the static waveform */
	peaks: number[];
	sampleRate: number;
}

/** Called with the live level history: 0..1, fixed length, newest last. */
export type VoiceLevelsListener = (levels: readonly number[]) => void;

/** Called with each PCM16 mono chunk at the capture rate. */
export type VoicePcmListener = (chunk: Int16Array) => void;

/** Called when the speech starts or stops being too quiet even at the highest gain. */
export type VoiceQuietListener = (quiet: boolean) => void;

export interface VoiceCaptureOptions {
	/** Rate of the PCM chunks and of the clip (default 16000) */
	sampleRate?: number;
	/** Length of a PCM chunk (default 100 ms) */
	chunkMs?: number;
	/** Values in the level history (default 48) */
	levelsLength?: number;
	/** Time between two level values (default 50 ms) */
	levelsIntervalMs?: number;
	/** Peaks of the clip (default 64) */
	peaksCount?: number;
	/** Extra constraints merged over the raw-signal ones (no echo cancellation, noise suppression or auto gain) */
	constraints?: MediaTrackConstraints;
	/** Microphone to record from, see resolveMicrophone(); left out, the system default */
	deviceId?: string;
	/** Use this stream instead of asking for the microphone; the capture stops its tracks too */
	stream?: MediaStream;
	/** Raise quiet speech (gain.ts): the streamed chunks as they go, the clip as a whole */
	boost?: boolean;
	/** Keep the audio for the clip of stop() (default true); off for a capture that only streams */
	keep?: boolean;
}

/**
 * How the engine reaches a server. The app wires its own URL resolution and
 * auth in, so the engine never imports app stores.
 */
export interface VoiceServerContext {
	/** Request target for an API path, e.g. `(path) => apiUrl(path, serverId)` */
	resolveUrl: (path: string) => string;
	/** HTTP headers such as the API key; a browser websocket cannot carry them */
	getHeaders?: () => Record<string, string>;
	/** Fetch to use, defaults to the global one */
	fetch?: typeof fetch;
	/** Base for relative URLs, defaults to `location.href` */
	baseHref?: string;
}

export interface TranscribeClipOptions {
	/** Model id, required by a router server */
	model?: string;
	/** ISO-639-1 language hint */
	language?: string;
	/** Replaces the model's own transcription prompt */
	prompt?: string;
	/** File name sent with the audio (default `audio.wav`) */
	filename?: string;
	signal?: AbortSignal;
}

export interface RealtimeTranscriberOptions {
	/** Model id, sent as `?model=` (the router routes on it) */
	model?: string;
	/** Rate of the PCM16 chunks given to `append` */
	sampleRate: number;
	/** ISO-639-1 language hint, used by a conversation model switched to transcription */
	language?: string;
	/** Sent as `?autoload=`; false keeps a router from loading the model */
	autoload?: boolean;
	connectTimeoutMs?: number;
	finishTimeoutMs?: number;
	/** New text of the current item, and the whole live text */
	onDelta?: (delta: string, text: string) => void;
	/** The whole transcript so far, once an item completes */
	onCompleted?: (text: string) => void;
	/** Errors after the session started; the session goes on unless finish() fails */
	onError?: (error: Error) => void;
}

export interface VoiceSessionOptions {
	/** Capture options, or a capture made by the caller */
	capture?: VoiceCaptureOptions | VoiceCapture;
	/** Try the realtime socket first (default true); off for servers behind a tunnel */
	realtime?: boolean;
	/** Where and with which model to transcribe; leave out to record only */
	transcribe?: {
		context: VoiceServerContext;
		model?: string;
		language?: string;
		autoload?: boolean;
	};
	onLevels?: VoiceLevelsListener;
	/** Whether the speech is too quiet even at the highest gain, when that changes */
	onQuiet?: VoiceQuietListener;
	/** Live text while speaking, only when the realtime socket streams it */
	onText?: (text: string) => void;
	/** Once known: true when text streams while speaking, false when it comes after recording */
	onRealtime?: (live: boolean) => void;
}

export interface VoiceSessionResult {
	clip: VoiceClip;
	/** Text the realtime socket gave while speaking, null when it streamed none */
	liveText: string | null;
	/**
	 * Resolves with the final transcript (realtime, else HTTP; a recording transcribed in pieces
	 * once more as a whole); null when not asked to transcribe
	 */
	transcript: Promise<string> | null;
}

export interface VoiceSession {
	readonly capture: VoiceCapture;
	/** Ends the recording and resolves with the clip and the transcript (or its promise) */
	stop(): Promise<VoiceSessionResult>;
	/** Drops the recording and closes everything */
	cancel(): void;
}

/** What a realtime conversation settled on with the server. */
export interface RealtimeConversationSession {
	/** Rate of the PCM16 chunks of the replies */
	outputRate: number;
	/** The model listens while it speaks and takes turns by itself; otherwise the client ends each turn */
	twoWay: boolean;
}

/** A tool the model can call while it talks, as the realtime API lists them. */
export interface VoiceTool {
	type: 'function';
	name: string;
	description?: string;
	/** JSON schema of the arguments */
	parameters?: object;
}

/** A call the model makes while it talks. */
export interface VoiceToolCall {
	id: string;
	name: string;
	/** The arguments as the model wrote them: a JSON string */
	arguments: string;
}

/**
 * Runs a call and resolves to the text the model reads as its result; a rejection is told to the
 * model as an error. The signal aborts when the conversation ends.
 */
export type VoiceToolRunner = (call: VoiceToolCall, signal: AbortSignal) => Promise<string>;

export interface RealtimeConversationOptions {
	/** Model id, sent as `?model=` (the router routes on it) */
	model?: string;
	/** Sent as `?autoload=`; false keeps a router from loading the model */
	autoload?: boolean;
	/** Rate of the PCM16 chunks given to `append` */
	sampleRate: number;
	/** The system prompt */
	instructions?: string;
	/** What the model can call; `onToolCall` runs the calls */
	tools?: VoiceTool[];
	/** One of the server's `voices`; left out, the model's default */
	voice?: string;
	connectTimeoutMs?: number;
	/** The next PCM16 mono chunk of the reply */
	onAudio?: (samples: Int16Array) => void;
	/** The session ended without close(), with the server's reason when it gave one */
	onClose?: (error: Error) => void;
	/** The server refused something; the session goes on */
	onError?: (error: Error) => void;
	onResponseEnd?: () => void;
	onResponseStart?: () => void;
	/** New text of the reply, sent ahead of the audio that says it */
	onText?: (delta: string) => void;
	onToolCall?: VoiceToolRunner;
	/** What the model is told a call came to, an error or a stop included */
	onToolResult?: (callId: string, result: string) => void;
}

/** What the model says in one turn of a voice conversation. */
export interface VoiceReply {
	id: number;
	/** Characters of `text` heard so far */
	spoken: number;
	text: string;
}

/** A tool call of a voice conversation, and what became of it. */
export interface VoiceToolUse extends VoiceToolCall {
	/** The reply it came after, 0 before the first one */
	replyId: number;
	/** What the model was told the call came to, null while the tool runs */
	result: string | null;
}

export interface VoiceConversationOptions {
	/** Capture options, or a capture made by the caller */
	capture?: VoiceCaptureOptions | VoiceCapture;
	context: VoiceServerContext;
	/** Model id, required by a router server */
	model?: string;
	autoload?: boolean;
	/** The system prompt */
	instructions?: string;
	/** What the model can call; `onToolCall` runs the calls */
	tools?: VoiceTool[];
	/** One of the server's `voices`; left out, the model's default */
	voice?: string;
	/** The conversation ended by itself, e.g. as the context is full */
	onEnd?: (error: Error) => void;
	/** The server refused something; the conversation goes on */
	onError?: (error: Error) => void;
	onLevels?: VoiceLevelsListener;
	/** A reply that is new, or whose text or spoken part grew */
	onReply?: (reply: VoiceReply) => void;
	onState?: (state: VoiceConversationState) => void;
	onToolCall?: VoiceToolRunner;
	/** A tool call that is new, or that came to its end */
	onToolUse?: (use: VoiceToolUse) => void;
	/** The user started or stopped talking */
	onUserSpeaking?: (speaking: boolean) => void;
}
