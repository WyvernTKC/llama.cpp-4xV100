/**
 * DecisionService - executor for the decide tool, on top of POST /decision
 *
 * Judges the items one after the other: a request holds one text, and a server
 * with one slot answers one request at a time anyway.
 */

import { AGENT_TOOLS, API_DECISION, IMAGE } from '#lib/constants/index.ts';
import { DatabaseService } from '#lib/services/database.service.ts';
import type {
	ApiDecisionRequest,
	ApiDecisionResponse,
	DatabaseMessage,
	ToolExecutionResult
} from '#lib/types/index.ts';
import { ApiError, apiPost } from '#lib/utils/api-fetch.ts';
import { capImageDataUrlSize } from '#lib/utils/cap-img-size.ts';
import {
	type DecideAnswer,
	type DecideItemResult,
	decideRequestQuestions,
	type DecideResult,
	type DecideSource,
	expandDecideItems,
	filterByLeafNodeId,
	isDecideHandle,
	normalizeDecideArgs,
	readDecideAnswer,
	resolveDecideHandle,
	throwIfAborted
} from '#lib/utils/index.ts';

/** Text sent with an item that is only an image: the endpoint wants some. */
const IMAGE_ONLY_STATE = 'See the image.';

export interface DecideContext {
	/** Data URL of every image of the chat, by ref id. */
	attachmentRefs: ReadonlyMap<string, string>;
	conversationId: string;
	model: string;
	toolCallId: string;
}

function errorResult(message: string): ToolExecutionResult {
	return { content: `Error: ${message}`, isError: true };
}

export class DecisionService {
	/** Ask the server; a stop through `signal` throws an abort, which the server sees as a closed request. */
	static async ask(
		request: ApiDecisionRequest,
		signal?: AbortSignal
	): Promise<ApiDecisionResponse> {
		try {
			return await apiPost<ApiDecisionResponse>(API_DECISION, request, { signal });
		} catch (error) {
			// apiPost words every failed fetch as a network error, a stopped one too
			throwIfAborted(signal);

			throw error;
		}
	}

	/** Why the server gave no answer, written for the model. */
	static describeError(error: unknown): string {
		const message = error instanceof Error ? error.message : String(error);

		if (!(error instanceof ApiError)) return message;

		if (error.status === 404) return 'this server has no /decision endpoint, decide cannot be used';

		if (error.status === 501) return `decide cannot be used for this here: ${message}`;

		return `the server refused the request (${error.status}): ${message}`;
	}

	static async executeTool(
		args: Record<string, unknown>,
		ctx: DecideContext,
		signal?: AbortSignal
	): Promise<ToolExecutionResult> {
		const wanted = normalizeDecideArgs(args);

		if ('error' in wanted) return errorResult(wanted.error);

		const { items, offset, questions, splitLines } = wanted;
		const branch = items.some(isDecideHandle) ? await this.loadBranch(ctx.conversationId) : [];

		let sources: DecideSource[];

		try {
			sources = expandDecideItems(items, splitLines, (handle) =>
				resolveDecideHandle(handle, { ...ctx, branch })
			);
		} catch (error) {
			return errorResult(this.describeError(error));
		}

		const batch = sources.slice(offset, offset + AGENT_TOOLS.DECIDE_MAX_ITEMS);

		if (batch.length === 0) {
			return errorResult(`no item at offset ${offset}, there are ${sources.length}`);
		}

		const requestQuestions = decideRequestQuestions(questions);
		const results: DecideItemResult[] = [];

		let answered = 0;
		let failure: string | undefined;

		for (const source of batch) {
			try {
				const { answers } = await this.ask(
					{
						...(source.images.length > 0 && { images: await this.prepareImages(source.images) }),
						...(ctx.model && { model: ctx.model }),
						questions: requestQuestions,
						state: source.text || IMAGE_ONLY_STATE
					},
					signal
				);
				const read = questions
					.map((q): [string, DecideAnswer | null] => [q.id, readDecideAnswer(q, answers[q.id])])
					.filter((entry): entry is [string, DecideAnswer] => entry[1] !== null);

				results.push({ answers: Object.fromEntries(read), item: source.label });
				answered++;
			} catch (error) {
				throwIfAborted(signal);

				failure = this.describeError(error);

				// a refused request can be about this item alone, such as a text too long for the
				// context; any other failure would meet the next items too
				if (!(error instanceof ApiError) || error.status !== 400) break;

				results.push({ error: failure, item: source.label });
			}
		}

		if (answered === 0) return errorResult(failure ?? 'the server gave no answer');

		const next = offset + results.length;
		const notes = [
			results.length < batch.length && `Stopped early: ${failure}.`,
			next < sources.length && `Call again with offset ${next} for the other items.`,
			results.some((r) => Object.values(r.answers ?? {}).some((a) => a.coverage !== undefined)) &&
				'An answer with a coverage is unreliable: the model wanted to write something other than one of the options.'
		].filter(Boolean);

		return {
			content: JSON.stringify({
				results,
				total_items: sources.length,
				...(next < sources.length && { next_offset: next }),
				...(notes.length > 0 && { note: notes.join(' ') })
			} satisfies DecideResult),
			isError: false
		};
	}

	/** The chat as the running flow stored it so far, the tool results of this reply included. */
	private static async loadBranch(conversationId: string): Promise<readonly DatabaseMessage[]> {
		const [conversation, messages] = await Promise.all([
			DatabaseService.getConversation(conversationId),
			DatabaseService.getConversationMessages(conversationId)
		]);

		return filterByLeafNodeId(messages, conversation?.currNode ?? '', false);
	}

	/** The images as a chat message sends them: capped in size, in a format the server reads. */
	private static async prepareImages(images: string[]): Promise<string[]> {
		return Promise.all(
			images.map((url) => capImageDataUrlSize(url, IMAGE.MAX_MEGAPIXELS).catch(() => url))
		);
	}
}
