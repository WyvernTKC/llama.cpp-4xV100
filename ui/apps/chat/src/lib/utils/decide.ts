// What the decide tool reads and returns: the texts and images its items name
// in the chat, the request it sends to /decision, and the answers as the
// model and the chat view read them.

import { DECIDE_YES_NO, type DecideQuestion } from './agent-tools';
import { formatAttachmentText } from './formatters';
import {
	AGENT_TOOLS,
	ATTACHMENT_REF_PREFIX,
	DECIDE_MESSAGE_REF_PREFIX,
	DECIDE_MESSAGE_REF_REGEX,
	NEWLINE
} from '#lib/constants/index.ts';
import {
	AttachmentLabel,
	AttachmentType,
	BuiltInTool,
	DecideMessageRef,
	DecideQuestionType,
	MessageRole,
	MessageType
} from '#lib/enums/index.ts';
import type {
	ApiDecisionAnswer,
	ApiDecisionQuestion,
	DatabaseMessage,
	DatabaseMessageExtra
} from '#lib/types/index.ts';

/** One thing decide judges. */
export interface DecideSource {
	/** Data URLs. */
	images: string[];
	/** What names it in the result. */
	label: string;
	text: string;
}

/** One answer of decide as the model reads it. */
export interface DecideAnswer {
	/** The most probable option. */
	answer: string;
	/** Given only when it is low, see AGENT_TOOLS.DECIDE_LOW_COVERAGE. */
	coverage?: number;
	/** By option, without the improbable ones. */
	probabilities: Record<string, number>;
	/** The expected level of a score question, 0 for the lowest. */
	score?: number;
}

export interface DecideItemResult {
	/** By question id. */
	answers?: Record<string, DecideAnswer>;
	error?: string;
	item: string;
}

/** The result of a decide call, stored as JSON. */
export interface DecideResult {
	/** Where a further call goes on, when items are left. */
	next_offset?: number;
	note?: string;
	results: DecideItemResult[];
	total_items: number;
}

type NamedExtra = Exclude<DatabaseMessageExtra, { type: AttachmentType.IMAGE }>;

function shorten(text: string): string {
	const flat = text.replace(/\s+/g, ' ').trim();
	const max = AGENT_TOOLS.DECIDE_ITEM_LABEL_CHARS;

	return flat.length > max ? `${flat.slice(0, max)}...` : flat;
}

/** Whether an item names something in the chat rather than being the text itself. */
export function isDecideHandle(item: string): boolean {
	return item.startsWith(ATTACHMENT_REF_PREFIX) || item.startsWith(DECIDE_MESSAGE_REF_PREFIX);
}

/** The text of an attachment that has one, null for media. */
function attachmentText(extra: NamedExtra): string | null {
	return 'content' in extra && extra.content.trim() ? extra.content : null;
}

/** The images of a message's attachments, PDF pages sent as images included. */
function attachmentImages(extras: readonly DatabaseMessageExtra[] | undefined): string[] {
	return (extras ?? []).flatMap((extra) => {
		if (extra.type === AttachmentType.IMAGE) return [extra.base64Url];

		return extra.type === AttachmentType.PDF && extra.processedAsImages ? (extra.images ?? []) : [];
	});
}

/** The ids of the calls an assistant message made, all of them or one tool's. */
function toolCallIds(message: DatabaseMessage, toolName?: string): string[] {
	if (!message.toolCalls) return [];

	try {
		const calls = JSON.parse(message.toolCalls) as { function?: { name?: string }; id?: string }[];

		return calls
			.filter((call) => !toolName || call.function?.name === toolName)
			.map((call) => call.id ?? '');
	} catch {
		return [];
	}
}

/**
 * The messages of one kind on the branch, newest first: without the ones the
 * app wrote, the turn that made this call, and the results of decide itself.
 */
function messagesOfKind(
	branch: readonly DatabaseMessage[],
	kind: DecideMessageRef,
	toolCallId: string
): DatabaseMessage[] {
	const ownResults = new Set(branch.flatMap((m) => toolCallIds(m, BuiltInTool.BROWSER_DECIDE)));

	return branch
		.filter((m) => {
			if (m.type === MessageType.COMPACTION || m.isSynthetic) return false;

			switch (kind) {
				case DecideMessageRef.ASSISTANT:
					return (
						m.role === MessageRole.ASSISTANT &&
						m.content.trim() !== '' &&
						!toolCallIds(m).includes(toolCallId)
					);
				case DecideMessageRef.TOOL:
					return m.role === MessageRole.TOOL && !ownResults.has(m.toolCallId ?? '');
				case DecideMessageRef.USER:
					return m.role === MessageRole.USER;
			}
		})
		.reverse();
}

function resolveMessage(
	handle: string,
	branch: readonly DatabaseMessage[],
	toolCallId: string
): DecideSource {
	const match = handle.match(DECIDE_MESSAGE_REF_REGEX);

	if (!match) {
		const known = Object.values(DecideMessageRef).map((ref) => DECIDE_MESSAGE_REF_PREFIX + ref);

		throw new Error(`Unknown handle "${handle}", use one of ${known.join(', ')}`);
	}

	const messages = messagesOfKind(branch, match[1] as DecideMessageRef, toolCallId);
	const message = messages[Math.max(1, Number(match[2] ?? 1)) - 1];

	if (!message) {
		throw new Error(`No message for "${handle}", this chat has ${messages.length} of that kind`);
	}

	// the whole message as the model read it: its attached files, then its text
	const files = (message.extra ?? []).flatMap((extra) => {
		if (extra.type === AttachmentType.IMAGE) return [];

		if (extra.type === AttachmentType.PDF && extra.processedAsImages) return [];

		const text = attachmentText(extra);

		return text === null ? [] : [formatAttachmentText(AttachmentLabel.FILE, extra.name, text)];
	});

	return {
		images: attachmentImages(message.extra),
		// with the start of its text, so that a handle that counts wrong shows in the result
		label: shorten(`${handle} ${message.content}`),
		text: [...files, message.content].join(NEWLINE).trim()
	};
}

function resolveAttachment(
	handle: string,
	branch: readonly DatabaseMessage[],
	attachmentRefs: ReadonlyMap<string, string>
): DecideSource {
	const name = handle.slice(ATTACHMENT_REF_PREFIX.length).trim();
	const image = attachmentRefs.get(name);

	if (image) return { images: [image], label: handle, text: '' };

	const extras = branch.flatMap((m) => m.extra ?? []);
	// a file attached twice under one name: the newest
	const extra = extras.findLast((e) => e.name === name);

	if (!extra) {
		const names = [...new Set(extras.map((e) => e.name))];

		throw new Error(
			`No attachment "${name}" in this chat, ${names.length > 0 ? `it has ${names.join(', ')}` : 'it has none'}`
		);
	}

	if (extra.type === AttachmentType.IMAGE) {
		return { images: [extra.base64Url], label: handle, text: '' };
	}

	const text = attachmentText(extra);

	if (text !== null) return { images: [], label: handle, text };

	const images = attachmentImages([extra]);

	if (images.length === 0) throw new Error(`"${name}" holds no text and no image to judge`);

	return { images, label: handle, text: '' };
}

/**
 * What a handle names on the branch: an attachment by image id or file name,
 * or a message counted back from the newest. Throws with the reason, written
 * for the model, when there is no such thing.
 */
export function resolveDecideHandle(
	handle: string,
	chat: {
		attachmentRefs: ReadonlyMap<string, string>;
		branch: readonly DatabaseMessage[];
		/** The decide call that asks. */
		toolCallId: string;
	}
): DecideSource {
	const source = handle.startsWith(DECIDE_MESSAGE_REF_PREFIX)
		? resolveMessage(handle, chat.branch, chat.toolCallId)
		: resolveAttachment(handle, chat.branch, chat.attachmentRefs);

	if (!source.text.trim() && source.images.length === 0) throw new Error(`"${handle}" is empty`);

	if (source.images.length > AGENT_TOOLS.DECIDE_MAX_IMAGES) {
		throw new Error(
			`"${handle}" holds ${source.images.length} images, an item can have ${AGENT_TOOLS.DECIDE_MAX_IMAGES}: pass them one by one`
		);
	}

	return source;
}

/** The items to judge one by one: with `splitLines` every line of a text is one, without its list mark. */
export function expandDecideItems(
	items: readonly string[],
	splitLines: boolean,
	resolve: (handle: string) => DecideSource
): DecideSource[] {
	return items.flatMap((item) => {
		const source = isDecideHandle(item)
			? resolve(item)
			: { images: [], label: shorten(item), text: item };

		if (!splitLines || !source.text) return [source];

		return source.text
			.split(/\r?\n/)
			.map((line) => line.replace(/^\s*(?:[-*+]|\d+[.)])\s+/, '').trim())
			.filter(Boolean)
			.map((line) => ({ images: [], label: shorten(line), text: line }));
	});
}

/** The questions as /decision takes them. */
export function decideRequestQuestions(
	questions: readonly DecideQuestion[]
): Record<string, ApiDecisionQuestion> {
	return Object.fromEntries(
		questions.map(({ id, options, question, type }): [string, ApiDecisionQuestion] => {
			switch (type) {
				case DecideQuestionType.CHOICE:
					return [
						id,
						{
							criteria: Object.fromEntries(options.map((option) => [option, null])),
							instructions: question,
							type: 'choice'
						}
					];
				case DecideQuestionType.SCORE:
					return [id, { criteria: options, instructions: question, type: 'score' }];
				case DecideQuestionType.YES_NO:
					return [id, { instructions: question, type: 'noul' }];
			}
		})
	);
}

/** Three decimals say all an uncalibrated probability can. */
function round(value: number): number {
	return Math.round(value * 1000) / 1000;
}

/** An answer of /decision as decide returns it; null when the server left the question out. */
export function readDecideAnswer(
	question: DecideQuestion,
	answer: ApiDecisionAnswer | undefined
): DecideAnswer | null {
	if (!answer) return null;

	const { options, type } = question;
	const all: [string, number][] =
		type === DecideQuestionType.YES_NO
			? [
					[DECIDE_YES_NO[0], answer.noul ?? 0],
					[DECIDE_YES_NO[1], 1 - (answer.noul ?? 0)]
				]
			: options.map((option, i) => [
					option,
					answer.probabilities?.[type === DecideQuestionType.SCORE ? String(i) : option] ?? 0
				]);
	const best = all.reduce((a, b) => (b[1] > a[1] ? b : a));
	const low = answer.coverage !== undefined && answer.coverage < AGENT_TOOLS.DECIDE_LOW_COVERAGE;

	return {
		answer: best[0],
		...(type === DecideQuestionType.SCORE &&
			answer.score !== undefined && { score: round(answer.score) }),
		probabilities: Object.fromEntries(
			all
				.filter((entry) => entry === best || entry[1] >= AGENT_TOOLS.DECIDE_MIN_PROBABILITY)
				.map(([option, p]) => [option, round(p)])
		),
		...(low && { coverage: round(answer.coverage ?? 0) })
	};
}

/** The stored result of a decide call; null when it is an error text. */
export function parseDecideResult(raw: string | undefined): DecideResult | null {
	if (!raw) return null;

	try {
		const parsed: unknown = JSON.parse(raw);

		return Array.isArray((parsed as DecideResult | null)?.results)
			? (parsed as DecideResult)
			: null;
	} catch {
		return null;
	}
}
