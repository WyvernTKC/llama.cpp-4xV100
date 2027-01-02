/**
 * AgenticStore - Llama Chat's side of the agentic loop
 *
 * The loop itself is `@ggml-org/llama-harness`: it streams each LLM turn, runs
 * the tool calls and enforces the turn limit. This store gives it what the
 * app owns: ChatService as its inference client, the enabled tools behind
 * the permission gate, and the callbacks that persist each turn as one
 * assistant message (with tool_calls) and one tool result message per call.
 *
 * Waits on the permission/continue/steering gates owned by {@link AgenticGates}.
 */

import {
	ContextOverflowError,
	type ContextOverflowInfo,
	createHarness,
	type InferenceClient,
	type InferenceEvent,
	type Message,
	type Tool,
	type ToolCall,
	type ToolContext,
	type ToolResult
} from '@ggml-org/llama-harness';
import type { ToolUserMedia } from '@ggml-org/llama-mcp';
import {
	AGENT_TOOLS,
	CHAT_TOOL_NAMES,
	CHAT_TOOLS,
	COMPACTION,
	DEFAULT_AGENTIC_CONFIG,
	IMAGE,
	NEWLINE,
	SUBAGENT_DISABLED_TOOLS,
	TOOL_DENIED_RESULT,
	VOICE_CONVERSATION_DISABLED_TOOLS
} from '#lib/constants/index.ts';
import {
	AUDIO_MIME_TO_EXTENSION,
	DATA_URI_BASE64_REGEX,
	DEFAULT_AUDIO_EXTENSION,
	DEFAULT_IMAGE_EXTENSION,
	DEFAULT_VIDEO_EXTENSION,
	IMAGE_MIME_TO_EXTENSION,
	MCP_ATTACHMENT_NAME_PREFIX,
	VIDEO_MIME_TO_EXTENSION
} from '#lib/constants/index.ts';
import { BuiltInTool, ToolPermissionDecision } from '#lib/enums/index.ts';
import {
	AttachmentType,
	HarnessEventType,
	InferenceEventType,
	MessageRole,
	MessageType,
	MimeTypePrefix,
	ToolCallType,
	ToolSource
} from '#lib/enums/index.ts';
import { extensions } from '#lib/extensions/index.ts';
import { ChatHistoryService } from '#lib/services/chat-history.service.ts';
import { DecisionService } from '#lib/services/decision.service.ts';
import { ChatService } from '#lib/services/index.ts';
import { MemoryService } from '#lib/services/memory.service.ts';
import { NotificationService } from '#lib/services/notification.service.ts';
// direct imports between stores, not via the barrel, to avoid circular deps
import { AgenticGates } from '#lib/stores/agentic/gates.svelte.ts';
import { conversationsStore } from '#lib/stores/conversations/index.svelte.ts';
import { serverStore } from '#lib/stores/llama-server.svelte.ts';
import { modelsStore } from '#lib/stores/models/index.svelte.ts';
import { settingsStore } from '#lib/stores/settings/index.svelte.ts';
import { toolsStore } from '#lib/stores/tools.svelte.ts';
import { wakeupsStore } from '#lib/stores/wakeups.svelte.ts';
import type {
	AgenticChatToolRequests,
	AgenticFlowCallbacks,
	AgenticFlowOptions,
	AgenticMessage,
	AgenticToolPolicy,
	PendingPermissionRequest,
	SteeringMessage
} from '#lib/types/agentic.js';
import type { ApiChatMessageData } from '#lib/types/api.js';
import type { ChatMessagePromptProgress, ChatMessageTimings } from '#lib/types/chat.js';
import type { DatabaseMessage, DatabaseMessageExtra } from '#lib/types/database.js';
import type {
	AgenticConfig,
	AgenticFlowParams,
	AgenticFlowResult,
	AgenticSession,
	MCPToolCallProgress,
	OpenAIToolDefinition,
	PendingQuestion,
	SettingsConfigType,
	ToolExecutionResult
} from '#lib/types/index.ts';
import { createAsyncQueue } from '#lib/utils/async-queue.ts';
import {
	appendTextToContent,
	clampToolNumber,
	collectAttachmentRefs,
	contextReminderText,
	contextTokens,
	countSteps,
	createBase64DataUrl,
	describeTaskList,
	hasContextReminder,
	isAbortError,
	lastContextBearingMessage,
	normalizeAskArgs,
	normalizeConversationTitle,
	normalizeNotifyArgs,
	normalizeTaskList,
	subagentPrompt,
	subagentTitle,
	throwIfAborted,
	timingsTokens,
	truncateSubagentAnswer,
	uuid,
	withToolImageHandles
} from '#lib/utils/index.ts';
import { toolResultMediaParts } from '#lib/utils/media-content-parts.ts';
import { SvelteMap } from 'svelte/reactivity';

/** What the chat tools know about the conversation a flow started from. */
interface ChatToolFlowContext {
	/** Steps the model reads when the flow starts, what a compaction counts against. */
	baseSteps: number;
	/** The compaction epoch: the id of the last compaction node, empty before the first. */
	epoch: string;
	/** Context tokens of the last request before the flow, from the stored timings. */
	initialTokens: number;
	/** Whether the model was already reminded of the context size in this epoch. */
	reminded: boolean;
}

/** What a running flow keeps between the harness's events, its requests and its tools. */
interface AgenticFlowState {
	/** Data URL of every image the model can name by its attachment:// handle, by ref id. */
	attachmentRefs: Map<string, string>;
	chatTools: ChatToolFlowContext;
	/** The last timings a request of the flow reported, what the context is measured by. */
	lastTimings?: ChatMessageTimings;
	/** The last tool result of the previous turn, where a context reminder is stored. */
	lastToolResult: { content: string; id: string } | null;
	/** The turn running, from 0; back to 0 when the user grants more turns. */
	turn: number;
}

/** What a tool result carries back to the flow on the harness's tool_result event. */
interface ToolResultDetails {
	/** The media taken out of the result, stored with its message. */
	attachments: DatabaseMessageExtra[];
	/** The text stored, without the image handles the model reads in the result. */
	stored: string;
}

function isDatabaseMessage(
	message: AgenticFlowParams['messages'][number]
): message is DatabaseMessage {
	return 'convId' in message && typeof (message as DatabaseMessage).id === 'string';
}

/** A server error about the context's size, as the harness's overflow error a run recovers from. */
function asContextOverflow(error: unknown): unknown {
	const contextInfo = (error as { contextInfo?: ContextOverflowInfo } | null)?.contextInfo;

	return contextInfo ? new ContextOverflowError((error as Error).message, contextInfo) : error;
}

/**
 * Whether a response's timings show it filled the context of `model`, the run's, or else the active
 * conversation's: the server stops one token short of it.
 */
function fillsContext(timings: ChatMessageTimings | undefined, model?: string): boolean {
	const contextTotal = model ? modelsStore.contextSizeOf(model) : modelsStore.activeContextSize;

	return !!timings && contextTotal !== null && timingsTokens(timings) + 1 >= contextTotal;
}

function createDefaultSession(): AgenticSession {
	return {
		currentTurn: 0,
		executingToolCallId: null,
		flowRootMessageId: null,
		isRunning: false,
		lastError: null,
		liveLlm: null,
		pendingPermissionRequest: null,
		startedAt: null,
		streamingToolCall: null,
		toolCallStartedAt: {},
		totalToolCalls: 0
	};
}

function toAgenticMessages(messages: ApiChatMessageData[]): AgenticMessage[] {
	return messages.map((message) => {
		if (
			message.role === MessageRole.ASSISTANT &&
			message.tool_calls &&
			message.tool_calls.length > 0
		) {
			return {
				content: message.content,
				reasoning_content: message.reasoning_content,
				role: MessageRole.ASSISTANT,
				tool_calls: message.tool_calls.map((call, index) => ({
					function: {
						arguments: call.function?.arguments ?? '',
						name: call.function?.name ?? ''
					},
					id: call.id ?? `call_${index}`,
					type: (call.type as ToolCallType.FUNCTION) ?? ToolCallType.FUNCTION
				}))
			} satisfies AgenticMessage;
		}

		if (message.role === MessageRole.ASSISTANT) {
			return {
				content: message.content,
				reasoning_content: message.reasoning_content,
				role: MessageRole.ASSISTANT
			} satisfies AgenticMessage;
		}

		if (message.role === MessageRole.TOOL && message.tool_call_id) {
			return {
				// a stored tool result can hold media parts after its text
				content: message.content,
				role: MessageRole.TOOL,
				tool_call_id: message.tool_call_id
			} satisfies AgenticMessage;
		}

		return {
			content: message.content,
			role: message.role as MessageRole.SYSTEM | MessageRole.USER
		} satisfies AgenticMessage;
	});
}

/** The timings with the task's wall time since `startedAt` on its run totals, when it has them. */
function withTotalTime<T extends ChatMessageTimings | undefined>(timings: T, startedAt: number): T {
	if (!timings?.agentic) return timings;

	return { ...timings, agentic: { ...timings.agentic, totalMs: Date.now() - startedAt } };
}

class AgenticStore {
	// what the chat tools asked for during the running flow, per conversation
	private chatToolRequests = new Map<string, AgenticChatToolRequests>();
	// permission, continue and steering gates the loop waits on between turns
	private gates = new AgenticGates();
	// compaction epoch the context reminder went out in, per conversation
	private remindedEpochs = new Map<string, string>();
	private sessions = new SvelteMap<string, AgenticSession>();
	// the chat each run_subagent call runs in, by tool call id, for its block
	private subagentChats = new SvelteMap<string, string>();
	// what each running MCP tool call last reported, by tool call id, for its block
	private toolCallProgress = new SvelteMap<string, MCPToolCallProgress>();
	/** The last permission asked for a voice conversation, the next one waits for it. */
	private voicePermission: Promise<unknown> = Promise.resolve();

	clearError(conversationId: string): void {
		this.updateSession(conversationId, { lastError: null });
	}

	clearSession(conversationId: string): void {
		this.sessions.delete(conversationId);
	}

	/**
	 * Clear the pending steering message without consuming it.
	 */
	clearSteeringMessage(conversationId: string): void {
		this.gates.clearSteeringMessage(conversationId);
	}

	constructor() {
		// drop per-conversation session state when the conversation is deleted,
		// otherwise every conversation that ever ran a flow leaks a session here
		conversationsStore.onConversationsDeleted((convIds) => {
			for (const convId of convIds) {
				this.sessions.delete(convId);
				this.chatToolRequests.delete(convId);
				this.remindedEpochs.delete(convId);
			}
		});
	}

	/**
	 * The chat tool requests of the flow that just ended, cleared on read.
	 * Called by chatStore after the agentic flow exits.
	 */
	consumeChatToolRequests(conversationId: string): AgenticChatToolRequests {
		const requests = this.chatToolRequests.get(conversationId) ?? {
			compact: false,
			renamed: false
		};

		this.chatToolRequests.delete(conversationId);

		return requests;
	}

	/**
	 * Consume and return the pending steering message for re-sending.
	 * Called by chatStore after the agentic flow exits.
	 */
	consumePendingSteeringMessage(conversationId: string): SteeringMessage | null {
		return this.gates.consumePendingSteeringMessage(conversationId);
	}

	getConfig(settings: SettingsConfigType): AgenticConfig {
		const maxTurns = Number(settings.agenticMaxTurns) || DEFAULT_AGENTIC_CONFIG.maxTurns;
		const hasTools = toolsStore.providers.some(
			(provider) => (provider.enabled?.() ?? true) && provider.isConfigured()
		);

		return {
			enabled: hasTools && DEFAULT_AGENTIC_CONFIG.enabled,
			maxTurns
		};
	}

	getExecutingToolCallId(conversationId: string): string | null {
		return this.sessions.get(conversationId)?.executingToolCallId ?? null;
	}

	// read-only: safe to call from derivations, unlike getSession
	getFlowRootMessageId(conversationId: string): string | null {
		return this.sessions.get(conversationId)?.flowRootMessageId ?? null;
	}

	getLastError(conversationId: string): Error | null {
		return this.sessions.get(conversationId)?.lastError ?? null;
	}

	// read-only: safe to call from derivations, unlike getSession
	getLiveLlmTotals(conversationId: string): AgenticSession['liveLlm'] {
		return this.sessions.get(conversationId)?.liveLlm ?? null;
	}

	getPendingContinueRequest(conversationId: string): boolean {
		return this.gates.getPendingContinueRequest(conversationId);
	}

	getPendingPermissionRequest(conversationId: string): PendingPermissionRequest | null {
		return this.gates.getPendingPermissionRequest(conversationId);
	}

	/** The ask_user question the conversation waits on. */
	getPendingQuestion(conversationId: string): PendingQuestion | null {
		return this.gates.getPendingQuestion(conversationId);
	}

	getPendingSteeringMessageContent(conversationId: string): string | null {
		return this.gates.getPendingSteeringMessageContent(conversationId);
	}

	getPendingSteeringMessageExtras(conversationId: string): DatabaseMessageExtra[] | undefined {
		return this.gates.getPendingSteeringMessageExtras(conversationId);
	}

	getSession(conversationId: string): AgenticSession {
		let session = this.sessions.get(conversationId);

		if (!session) {
			session = createDefaultSession();
			this.sessions.set(conversationId, session);
		}

		return session;
	}

	/** When the running flow started (ms since epoch), or null when idle. */
	getStartedAt(conversationId: string): number | null {
		return this.sessions.get(conversationId)?.startedAt ?? null;
	}

	getStreamingToolCall(conversationId: string): { name: string; arguments: string } | null {
		return this.sessions.get(conversationId)?.streamingToolCall ?? null;
	}

	/** The chat a run_subagent call runs in, while it runs and after. */
	getSubagentConversation(toolCallId: string): string | null {
		return this.subagentChats.get(toolCallId) ?? null;
	}

	/** The last progress a running MCP tool call reported, null when none. */
	getToolCallProgress(toolCallId: string): MCPToolCallProgress | null {
		return this.toolCallProgress.get(toolCallId) ?? null;
	}

	/** When a call of the running flow started (ms since epoch), or null when it has not. */
	getToolCallStartedAt(conversationId: string, toolCallId: string): number | null {
		return this.sessions.get(conversationId)?.toolCallStartedAt[toolCallId] ?? null;
	}

	getTotalToolCalls(conversationId: string): number {
		return this.sessions.get(conversationId)?.totalToolCalls ?? 0;
	}

	/** Whether the running flow asked for a compaction once it ends. */
	hasCompactionRequest(conversationId: string): boolean {
		return this.chatToolRequests.get(conversationId)?.compact ?? false;
	}

	hasPendingSteeringMessage(conversationId: string): boolean {
		return this.gates.hasPendingSteeringMessage(conversationId);
	}

	/**
	 * Queue a steering message. When the current agentic turn completes,
	 * the flow exits and the caller re-sends the message as a normal chat message.
	 */
	injectSteeringMessage(
		conversationId: string,
		content: string,
		extras?: DatabaseMessageExtra[]
	): void {
		this.gates.injectSteeringMessage(conversationId, content, extras);
	}

	isRunning(conversationId: string): boolean {
		return this.sessions.get(conversationId)?.isRunning ?? false;
	}

	/**
	 * What a request of the chat sends under this tool policy: its messages
	 * as the agentic flow shapes them, and the tools it offers, none when the
	 * flow does not run. A request built from it shares the prefix the server
	 * cached for the conversation.
	 */
	async requestFor(
		messages: ApiChatMessageData[],
		toolPolicy?: AgenticToolPolicy
	): Promise<{ messages: ApiChatMessageData[]; tools: OpenAIToolDefinition[] }> {
		const tools = await this.toolsFor(toolPolicy);

		return {
			messages: tools.length > 0 ? (toAgenticMessages(messages) as ApiChatMessageData[]) : messages,
			tools
		};
	}

	resolveContinue(conversationId: string, shouldContinue: boolean): void {
		this.gates.resolveContinue(conversationId, shouldContinue);
	}

	resolvePermission(conversationId: string, decision: ToolPermissionDecision): void {
		this.gates.resolvePermission(conversationId, decision);
	}

	/** Answer the open ask_user question of a conversation; false when there is none. */
	resolveQuestion(conversationId: string, answer: string): boolean {
		return this.gates.resolveQuestion(conversationId, answer);
	}

	async runAgenticFlow(params: AgenticFlowParams): Promise<AgenticFlowResult> {
		const {
			callbacks,
			conversationId,
			flowRootMessageId,
			messages,
			options = {},
			signal,
			toolPolicy
		} = params;

		// Clear any pending permissions/continue requests for this conversation when starting a new flow
		this.gates.clear(conversationId);
		this.chatToolRequests.delete(conversationId);

		const agenticConfig = this.getConfig(settingsStore.config);
		const tools = await this.toolsFor(toolPolicy);

		if (tools.length === 0) {
			return { handled: false };
		}

		console.log(`[AgenticStore] Starting agentic flow with ${tools.length} tools`);

		const normalizedMessages: ApiChatMessageData[] = await ChatService.normalizeMessagesForApi(
			messages,
			options.model
		);

		this.updateSession(conversationId, {
			currentTurn: 0,
			flowRootMessageId: flowRootMessageId ?? null,
			isRunning: true,
			lastError: null,
			liveLlm: null,
			startedAt: Date.now(),
			toolCallStartedAt: {},
			totalToolCalls: 0
		});

		const flowCleanups = this.startFlowHooks(conversationId);

		try {
			await this.executeAgenticLoop({
				agenticConfig,
				attachmentRefs: collectAttachmentRefs(messages),
				callbacks,
				chatTools: this.chatToolFlowContext(conversationId, messages),
				conversationId,
				messages: normalizedMessages,
				options,
				signal,
				toolPolicy,
				tools
			});

			return { handled: true };
		} catch (error) {
			const normalizedError = error instanceof Error ? error : new Error(String(error));

			this.updateSession(conversationId, { lastError: normalizedError });
			callbacks.onError?.(normalizedError);

			return { error: normalizedError, handled: true };
		} finally {
			this.updateSession(conversationId, {
				flowRootMessageId: null,
				isRunning: false,
				liveLlm: null,
				startedAt: null,
				toolCallStartedAt: {}
			});

			for (const cleanup of flowCleanups) {
				try {
					await cleanup();
				} catch (err) {
					console.warn('[AgenticStore] A flow hook failed to clean up:', err);
				}
			}
		}
	}

	/**
	 * Runs a call of a voice conversation and resolves to the text the model reads: no flow, but
	 * the same permission gate and tools. Calls run side by side, the user is asked about one at a
	 * time.
	 */
	async runVoiceTool(params: {
		conversationId: string;
		model: string;
		signal: AbortSignal;
		toolCall: ToolCall;
		toolPolicy?: AgenticToolPolicy;
	}): Promise<string> {
		const { conversationId, model, signal, toolCall, toolPolicy } = params;
		const toolName = toolCall.function.name;
		const permission = this.voicePermission.then(() =>
			signal.aborted
				? ToolPermissionDecision.DENY
				: this.gates.requestPermission(
						conversationId,
						toolName,
						toolsStore.getToolServerLabel(toolName),
						toolCall.id,
						signal
					)
		);

		this.voicePermission = permission;

		if ((await permission) === ToolPermissionDecision.DENY) return TOOL_DENIED_RESULT;

		const { content } = await this.dispatchTool({
			callbacks: {},
			context: { signal, update: () => {} },
			conversationId,
			effectiveModel: model,
			flow: {
				attachmentRefs: new Map(),
				chatTools: { baseSteps: 0, epoch: '', initialTokens: 0, reminded: false },
				lastToolResult: null,
				turn: 0
			},
			toolCall,
			toolPolicy
		});

		return this.extractBase64Attachments(content).cleanedResult;
	}

	/** The tools a voice conversation offers under a policy. */
	async voiceTools(toolPolicy?: AgenticToolPolicy): Promise<OpenAIToolDefinition[]> {
		const tools = await this.toolsFor(toolPolicy);

		return tools.filter(
			({ function: { name } }) => !VOICE_CONVERSATION_DISABLED_TOOLS.includes(name)
		);
	}

	private buildAttachmentName(mimeType: string, index: number): string {
		let extension = IMAGE_MIME_TO_EXTENSION[mimeType] ?? DEFAULT_IMAGE_EXTENSION;

		if (mimeType.startsWith(MimeTypePrefix.AUDIO)) {
			extension = AUDIO_MIME_TO_EXTENSION[mimeType] ?? DEFAULT_AUDIO_EXTENSION;
		} else if (mimeType.startsWith(MimeTypePrefix.VIDEO)) {
			extension = VIDEO_MIME_TO_EXTENSION[mimeType] ?? DEFAULT_VIDEO_EXTENSION;
		}

		return `${MCP_ATTACHMENT_NAME_PREFIX}-${Date.now()}-${index}.${extension}`;
	}

	/** What the chat tools know about the conversation, from the messages a flow starts with. */
	private chatToolFlowContext(
		conversationId: string,
		messages: AgenticFlowParams['messages']
	): ChatToolFlowContext {
		const stored = messages.filter(isDatabaseMessage);

		let boundary: DatabaseMessage | undefined;

		for (let i = stored.length - 1; i >= 0 && !boundary; i--) {
			if (stored[i].type === MessageType.COMPACTION) boundary = stored[i];
		}

		const epoch = boundary?.id ?? '';
		const since = boundary?.timestamp ?? 0;
		// the steps a compaction keeps are older than its node, so only a reminder
		// stored after the node counts for this epoch
		const remindedInStore = stored.some(
			(m) =>
				m.timestamp > since && m.type !== MessageType.COMPACTION && hasContextReminder(m.content)
		);

		return {
			baseSteps: countSteps(stored),
			epoch,
			initialTokens: contextTokens(lastContextBearingMessage(stored)?.timings),
			reminded: remindedInStore || this.remindedEpochs.get(conversationId) === epoch
		};
	}

	/** The context size of the model a flow runs on, from its props or the server's. */
	private contextSize(model: string): number | null {
		return (model ? modelsStore.props.getModelContextSize(model) : null) ?? serverStore.contextSize;
	}

	/**
	 * Run a tool call with the provider that lists it: llama-server's, the
	 * browser's or an extension's. Throws when the call fails.
	 */
	private async dispatchTool(params: {
		callbacks: AgenticFlowCallbacks;
		context: ToolContext;
		conversationId: string;
		effectiveModel: string;
		flow: AgenticFlowState;
		toolCall: ToolCall;
		toolPolicy?: AgenticToolPolicy;
	}): Promise<ToolExecutionResult> {
		const { callbacks, context, conversationId, effectiveModel, flow, toolCall, toolPolicy } =
			params;
		const toolName = toolCall.function.name;
		const source = toolsStore.getToolSource(toolName);
		const provider = source ? toolsStore.providerFor(source) : undefined;

		if (!provider) throw new Error(`Unknown tool: ${toolName}`);

		// live output needs a result message that can change while the tool runs
		const showsLiveOutput = !!(
			callbacks.createToolResultMessage && callbacks.updateToolResultMessage
		);

		try {
			return await provider.execute(
				{ arguments: toolCall.function.arguments, id: toolCall.id, name: toolName },
				{
					// what the chat and agent tools ask of the running flow: they run as chats of their own
					agentTools: (name, args) =>
						CHAT_TOOL_NAMES.includes(name)
							? this.executeChatTool(name, args, {
									chatTools: flow.chatTools,
									conversationId,
									model: effectiveModel,
									sendInBackground: callbacks.sendInBackground,
									timings: flow.lastTimings,
									turn: flow.turn
								})
							: this.executeAgentTool(name, args, {
									attachmentRefs: flow.attachmentRefs,
									conversationId,
									model: effectiveModel,
									sendInBackground: callbacks.sendInBackground,
									signal: context.signal,
									toolCallId: toolCall.id,
									toolPolicy
								}),
					attachmentRefs: flow.attachmentRefs,
					conversationId,
					model: effectiveModel,
					onProgress: (fold) =>
						this.toolCallProgress.set(
							toolCall.id,
							fold(this.toolCallProgress.get(toolCall.id) ?? null)
						),
					signal: context.signal,
					update: showsLiveOutput ? (content) => context.update(content) : undefined
				}
			);
		} finally {
			this.toolCallProgress.delete(toolCall.id);
		}
	}

	/**
	 * Run the harness and turn its events into the flow's callbacks and the
	 * session state the UI reads.
	 */
	private async executeAgenticLoop(params: {
		chatTools: ChatToolFlowContext;
		conversationId: string;
		messages: ApiChatMessageData[];
		options: AgenticFlowOptions;
		tools: ReturnType<typeof toolsStore.getEnabledToolsForLLM>;
		toolPolicy?: AgenticToolPolicy;
		agenticConfig: AgenticConfig;
		attachmentRefs: Map<string, string>;
		callbacks: AgenticFlowCallbacks;
		signal?: AbortSignal;
	}): Promise<void> {
		const {
			agenticConfig,
			attachmentRefs,
			callbacks,
			chatTools,
			conversationId,
			messages,
			options,
			signal,
			toolPolicy,
			tools
		} = params;
		const {
			createAssistantMessage,
			createToolResultMessage,
			onAssistantTurnComplete,
			onChunk,
			onCompletionId,
			onFlowComplete,
			onModel,
			onReasoningChunk,
			onTimings,
			onToolCallsStreaming,
			onTurnComplete,
			prepareTurn,
			updateToolResultMessage
		} = callbacks;
		// the task's wall time, waits included, is stamped on every timings the run reports
		const startedAt = this.sessions.get(conversationId)?.startedAt ?? Date.now();
		const effectiveModel = options.model || modelsStore.models[0]?.model || '';
		const flow: AgenticFlowState = {
			attachmentRefs,
			chatTools,
			lastToolResult: null,
			turn: 0
		};
		const harness = createHarness(
			this.inferenceClient({
				callbacks,
				conversationId,
				flow,
				model: effectiveModel,
				options,
				tools
			})
		);
		const harnessTools: Tool[] = tools.map((definition) => ({
			definition,
			execute: (toolCall, context) =>
				this.executeTool({
					callbacks,
					context,
					conversationId,
					effectiveModel,
					flow,
					toolCall,
					toolPolicy,
					tools
				})
		}));
		// result messages of streaming tools, created while the tool runs, by tool call id
		const streamedResults = new SvelteMap<string, { content: string; messageId: string }>();

		// what the last request read and wrote, to measure the context before the next one
		let lastTimings: ChatMessageTimings | undefined;

		const events = harness.run(toAgenticMessages(messages) as Message[], harnessTools, signal, {
			interrupted: () => this.gates.hasPendingSteeringMessage(conversationId),
			maxTurns: agenticConfig.maxTurns,
			onTurnLimit: async () => {
				// Turn limit reached - ask user whether to continue
				const shouldContinue = await this.gates.requestContinue(conversationId, signal);

				// Yield to allow Svelte to flush the UI update
				await new Promise((r) => setTimeout(r, 0));

				return shouldContinue;
			},
			prepareTurn: async () => {
				const prepared = await prepareTurn?.(lastTimings);

				return prepared && (toAgenticMessages(prepared) as Message[]);
			}
		});

		let totalToolCallCount = 0;
		let lastStreamingToolCallName = '';
		let lastStreamingToolCallArgsLength = 0;

		for await (const event of events) {
			switch (event.type) {
				case HarnessEventType.TURN_START:
					this.updateSession(conversationId, { currentTurn: event.turn });
					flow.turn = event.turn - 1;
					lastStreamingToolCallName = '';
					lastStreamingToolCallArgsLength = 0;

					// the caller created the first turn's assistant message
					if (event.turn > 1 && createAssistantMessage) await createAssistantMessage();

					break;

				case HarnessEventType.TEXT:
					onChunk?.(event.delta);

					break;

				case HarnessEventType.REASONING:
					onReasoningChunk?.(event.delta);

					break;

				case HarnessEventType.TOOL_CALL_DELTA: {
					onToolCallsStreaming?.(event.toolCalls);

					const streamingCall = event.toolCalls[0]?.function;

					if (streamingCall) {
						const name = streamingCall.name || '';
						const args = streamingCall.arguments || '';
						const argsLengthBucket = Math.floor(args.length / 100);

						if (
							name !== lastStreamingToolCallName ||
							argsLengthBucket !== lastStreamingToolCallArgsLength
						) {
							lastStreamingToolCallName = name;
							lastStreamingToolCallArgsLength = argsLengthBucket;
							this.updateSession(conversationId, {
								streamingToolCall: { arguments: args, name }
							});
						}
					}

					break;
				}

				case HarnessEventType.TIMINGS:
					onTimings?.(event.timings, event.progress);

					if (event.timings) lastTimings = event.timings;

					// completed turns + in-flight turn live counts
					if (event.llm) this.updateSession(conversationId, { liveLlm: event.llm });

					break;

				case HarnessEventType.MODEL:
					onModel?.(event.model);

					break;

				case HarnessEventType.COMPLETION_ID:
					onCompletionId?.(event.id);

					break;

				case HarnessEventType.MESSAGE:
					this.updateSession(conversationId, { streamingToolCall: null });

					if (event.toolCalls && !event.final) {
						totalToolCallCount += event.toolCalls.length;
						this.updateSession(conversationId, { totalToolCalls: totalToolCallCount });
					}

					await onAssistantTurnComplete?.(
						event.content,
						event.reasoning,
						withTotalTime(event.timings, startedAt),
						event.toolCalls
					);

					break;

				case HarnessEventType.TOOL_CALL: {
					const started = this.sessions.get(conversationId)?.toolCallStartedAt ?? {};

					this.updateSession(conversationId, {
						toolCallStartedAt: { ...started, [event.toolCall.id]: Date.now() }
					});

					break;
				}

				case HarnessEventType.TOOL_UPDATE: {
					if (!createToolResultMessage || !updateToolResultMessage) break;

					const streamed = streamedResults.get(event.toolCall.id);

					if (streamed) {
						streamed.content = event.content;
						await updateToolResultMessage(streamed.messageId, event.content);
					} else {
						const message = await createToolResultMessage(
							event.toolCall.id,
							event.content,
							undefined,
							conversationsStore.activeConversation?.cwd
						);

						streamedResults.set(event.toolCall.id, {
							content: event.content,
							messageId: message.id
						});
					}

					break;
				}

				case HarnessEventType.TOOL_RESULT: {
					const details = event.result.details as ToolResultDetails | undefined;
					// stored without the image handles the model read: the chat view parses
					// the text, and a later request adds the handles again
					const content = details?.stored ?? event.result.content;
					const attachments = details?.attachments ?? [];
					const extras = attachments.length > 0 ? attachments : undefined;
					const streamed = streamedResults.get(event.toolCall.id);

					if (streamed) {
						// the message already shows the streamed output: rewrite it only when the result differs
						if (extras || content !== streamed.content) {
							await updateToolResultMessage?.(streamed.messageId, content, extras);
						}

						flow.lastToolResult = { content, id: streamed.messageId };
					} else if (createToolResultMessage) {
						// the extras go in with the message: appending them again would show each image twice
						const created = await createToolResultMessage(event.toolCall.id, content, extras);

						flow.lastToolResult = { content, id: created.id };
					}

					break;
				}

				case HarnessEventType.TURN_END:
					onTurnComplete?.(withTotalTime(event.timings, startedAt));

					break;

				case HarnessEventType.DONE:
					onFlowComplete?.(withTotalTime(event.timings, startedAt));

					// the output limit cut a tool call short, so it never ran: say so rather than end quietly
					if (event.reason === COMPACTION.FINISH_CUT && lastStreamingToolCallName)
						throw new Error(COMPACTION.TOOL_CALL_CUT_ERROR);

					break;

				case HarnessEventType.ERROR:
					onFlowComplete?.(withTotalTime(event.timings, startedAt));

					throw event.error;
			}
		}
	}

	/**
	 * Runs an agent tool: sleep, ask_user, decide, update_tasks, notify,
	 * schedule_wakeup and run_subagent. A stop through `signal` while one
	 * waits throws an abort, which ends the flow like any stopped tool.
	 */
	private async executeAgentTool(
		toolName: string,
		args: Record<string, unknown>,
		ctx: {
			attachmentRefs: ReadonlyMap<string, string>;
			conversationId: string;
			model: string;
			sendInBackground?: AgenticFlowCallbacks['sendInBackground'];
			signal?: AbortSignal;
			toolCallId: string;
			toolPolicy?: AgenticToolPolicy;
		}
	): Promise<ToolExecutionResult> {
		const { conversationId, signal } = ctx;

		switch (toolName) {
			case BuiltInTool.BROWSER_SLEEP: {
				const seconds = clampToolNumber(args.seconds, AGENT_TOOLS.SLEEP_MAX_SECONDS);
				const { slept, woken } = await this.sleep(conversationId, seconds, signal);

				return {
					content: woken
						? `Woke up after ${slept} of ${seconds} seconds: the user sent a message.`
						: `Waited ${slept} seconds.`,
					isError: false
				};
			}

			case BuiltInTool.BROWSER_ASK_USER: {
				const ask = normalizeAskArgs(args);

				if (!ask) {
					return {
						content: 'Error: ask_user needs a question and at least two different options.',
						isError: true
					};
				}

				const answer = await this.gates.requestAnswer(
					conversationId,
					{ ...ask, toolCallId: ctx.toolCallId },
					signal
				);

				if (signal?.aborted) throw new DOMException('Stopped', 'AbortError');

				if (answer === null) {
					return { content: 'The question was closed without an answer.', isError: false };
				}

				return { content: JSON.stringify({ answer }), isError: false };
			}

			case BuiltInTool.BROWSER_DECIDE:
				return DecisionService.executeTool(args, ctx, signal);

			case BuiltInTool.BROWSER_UPDATE_TASKS: {
				const tasks = normalizeTaskList(args);

				if (!tasks) {
					return {
						content: 'Error: update_tasks needs tasks, a list of { content, status }.',
						isError: true
					};
				}

				return { content: describeTaskList(tasks), isError: false };
			}

			case BuiltInTool.BROWSER_NOTIFY: {
				const notice = normalizeNotifyArgs(args);

				if (!notice) return { content: 'Error: the message is empty.', isError: true };

				const shown = await NotificationService.show(notice.title, notice.message);

				return {
					content:
						shown === 'system'
							? 'Notification shown.'
							: 'Shown inside the page: this browser does not allow system notifications here.',
					isError: false
				};
			}

			case BuiltInTool.BROWSER_SCHEDULE_WAKEUP: {
				const minutes = clampToolNumber(args.minutes, AGENT_TOOLS.WAKEUP_MAX_MINUTES);
				const note = typeof args.note === 'string' ? args.note.trim() : '';

				if (minutes === 0) {
					return {
						content: wakeupsStore.cancel(conversationId)
							? 'Wake-up cancelled.'
							: 'There was no wake-up to cancel.',
						isError: false
					};
				}

				if (!note) return { content: 'Error: the note is empty.', isError: true };

				const wakeup = wakeupsStore.schedule(conversationId, minutes, note);
				const at = new Date(wakeup.dueAt).toLocaleTimeString([], {
					hour: '2-digit',
					minute: '2-digit'
				});

				return {
					content: `Wake-up scheduled for ${at}, in ${Math.round(minutes * 10) / 10} minutes. It replaces any earlier one and fires only while the page is open.`,
					isError: false
				};
			}

			case BuiltInTool.BROWSER_RUN_SUBAGENT:
				return this.runSubagent(args, ctx);

			default:
				return { content: `Error: unknown agent tool ${toolName}.`, isError: true };
		}
	}

	/**
	 * Runs a chat tool: compaction, context usage, rename, search and read past
	 * conversations, new conversation, and the memory tools. A compaction is
	 * only requested here; chatStore runs it once the flow ends, since the loop
	 * holds the message list the model reads until then.
	 */
	private async executeChatTool(
		toolName: string,
		args: Record<string, unknown>,
		ctx: {
			chatTools: ChatToolFlowContext;
			conversationId: string;
			model: string;
			sendInBackground?: AgenticFlowCallbacks['sendInBackground'];
			timings?: ChatMessageTimings;
			turn: number;
		}
	): Promise<ToolExecutionResult> {
		const { chatTools, conversationId } = ctx;
		const requests = this.chatToolRequests.get(conversationId) ?? {
			compact: false,
			renamed: false
		};
		const preserve = Math.max(0, Number(settingsStore.config.compactionPreservedSteps) || 0);
		// steps once the reply ends: what the model read, this turn and the final answer
		const stepsAtEnd = chatTools.baseSteps + ctx.turn + 2;
		const canCompact = stepsAtEnd > preserve;

		switch (toolName) {
			case BuiltInTool.BROWSER_GET_CONTEXT_USAGE: {
				const used = ctx.timings ? contextTokens(ctx.timings) : chatTools.initialTokens;
				const total = this.contextSize(ctx.model);

				return {
					content: JSON.stringify({
						compaction_available: canCompact,
						compaction_keeps_last_steps: preserve,
						compaction_scheduled: requests.compact,
						context_size: total,
						percent_used: total ? Math.round((used / total) * 100) : null,
						used_tokens: used
					}),
					isError: false
				};
			}

			case BuiltInTool.BROWSER_COMPACT_CONVERSATION: {
				if (!canCompact) {
					return {
						content: `Nothing to compact yet: compaction keeps the last ${preserve} steps as written and this conversation has ${stepsAtEnd}.`,
						isError: false
					};
				}

				this.chatToolRequests.set(conversationId, { ...requests, compact: true });

				return {
					content: `Compaction scheduled. When this reply ends, everything before the last ${preserve} steps is replaced by a summary in your context, and the user still sees the full history. Finish your reply normally.`,
					isError: false
				};
			}

			case BuiltInTool.BROWSER_RENAME_CONVERSATION: {
				const title = normalizeConversationTitle(args.title);

				if (!title) return { content: 'Error: the title is empty.', isError: true };

				await conversationsStore.updateConversationName(conversationId, title);
				this.chatToolRequests.set(conversationId, { ...requests, renamed: true });

				return { content: `Renamed the conversation to "${title}".`, isError: false };
			}

			case BuiltInTool.BROWSER_SEARCH_CONVERSATIONS: {
				const { hits, partial } = await ChatHistoryService.search(args.query, conversationId);
				const note =
					hits.length === 0
						? 'No other conversation matches.'
						: partial
							? 'No conversation holds every word; these hold some of them.'
							: undefined;

				return { content: JSON.stringify({ conversations: hits, note }), isError: false };
			}

			case BuiltInTool.BROWSER_READ_CONVERSATION: {
				const id = typeof args.conversation_id === 'string' ? args.conversation_id : '';
				const read = await ChatHistoryService.read(id, Number(args.offset) || 0);

				if (!read) return { content: `Error: no conversation with id "${id}".`, isError: true };

				return { content: JSON.stringify(read), isError: false };
			}

			case BuiltInTool.BROWSER_NEW_CONVERSATION: {
				const title = normalizeConversationTitle(args.title) || 'New chat';
				const firstMessage =
					typeof args.first_message === 'string' ? args.first_message.trim() : '';
				const created = await conversationsStore.createConversationInBackground(title);
				const where = settingsStore.config.conversationTabs ? 'in a new tab' : 'in the chat list';

				// the new chat answers on its own while this flow goes on
				if (firstMessage && ctx.sendInBackground) {
					ctx
						.sendInBackground(created.id, firstMessage)
						.catch((error: unknown) =>
							console.error('[AgenticStore] The new conversation failed to start:', error)
						);
				}

				return {
					content: JSON.stringify({
						conversation_id: created.id,
						note: firstMessage
							? `The chat is ${where} and answers its first message on its own.`
							: `The chat is ${where}.`,
						title
					}),
					isError: false
				};
			}

			case BuiltInTool.BROWSER_SAVE_MEMORY: {
				const { created, memory } = await MemoryService.save(args.content, conversationId);

				return {
					content: created ? `Saved memory ${memory.id}.` : `Already saved as memory ${memory.id}.`,
					isError: false
				};
			}

			case BuiltInTool.BROWSER_SEARCH_MEMORIES: {
				const found = await MemoryService.search(
					args.query,
					CHAT_TOOLS.SEARCH_MEMORIES_MAX_RESULTS
				);

				return {
					content: JSON.stringify({
						memories: found.map((m) => ({
							content: m.content,
							id: m.id,
							saved: new Date(m.updatedAt).toISOString().slice(0, 10)
						}))
					}),
					isError: false
				};
			}

			case BuiltInTool.BROWSER_DELETE_MEMORY: {
				const id = typeof args.id === 'string' ? args.id : '';
				const removed = await MemoryService.remove(id);

				if (!removed) return { content: `Error: no single memory with id "${id}".`, isError: true };

				return { content: `Deleted memory ${removed.id}: ${removed.content}`, isError: false };
			}

			default:
				return { content: `Error: unknown chat tool ${toolName}.`, isError: true };
		}
	}

	/**
	 * A tool of the harness: the permission gate, then the call, then the
	 * result with its media taken out of the text.
	 */
	private async executeTool(params: {
		callbacks: AgenticFlowCallbacks;
		context: ToolContext;
		conversationId: string;
		effectiveModel: string;
		flow: AgenticFlowState;
		toolCall: ToolCall;
		toolPolicy?: AgenticToolPolicy;
		tools: OpenAIToolDefinition[];
	}): Promise<ToolResult> {
		const { context, conversationId, effectiveModel, flow, toolCall } = params;
		const toolName = toolCall.function.name;
		const serverLabel = toolsStore.getToolServerLabel(toolName);
		// Ask for permission before executing the tool
		const permission = await this.gates.requestPermission(
			conversationId,
			toolName,
			serverLabel,
			toolCall.id,
			context.signal
		);

		// Yield to allow Svelte to flush the UI update (hide permission dialog)
		await new Promise((r) => setTimeout(r, 0));

		throwIfAborted(context.signal);

		// the time waiting for permission does not count
		const toolStartTime = performance.now();

		let execution: ToolExecutionResult;

		// Streaming tools (currently only exec_shell_command): mark
		// the session so the matching renderer can switch to live mode.
		this.updateSession(conversationId, { executingToolCallId: toolCall.id });

		try {
			execution =
				permission === ToolPermissionDecision.DENY
					? { content: TOOL_DENIED_RESULT, isError: true }
					: await this.dispatchTool(params);
		} catch (error) {
			if (isAbortError(error)) throw error;

			execution = {
				content: `Error: ${error instanceof Error ? error.message : String(error)}`,
				isError: true
			};
		} finally {
			this.updateSession(conversationId, { executingToolCallId: null });
		}

		const durationMs = performance.now() - toolStartTime;
		const { attachments, cleanedResult } = this.extractBase64Attachments(execution.content);

		attachments.push(
			...this.userMediaAttachments(execution.userMedia ?? [], attachments.length + 1),
			...(execution.linkedVideos ?? []),
			...(execution.linkedFiles ?? [])
		);

		// a later call in this flow can pass these images on by their handles
		for (const attachment of attachments) {
			if (attachment.type === AttachmentType.IMAGE && attachment.refId) {
				flow.attachmentRefs.set(attachment.refId, attachment.base64Url);
			}
		}

		return {
			// the text the model reads, as it reads it again from the stored message
			content: withToolImageHandles(cleanedResult, attachments),
			details: { attachments, stored: cleanedResult } satisfies ToolResultDetails,
			durationMs,
			isError: execution.isError,
			parts: await toolResultMediaParts(
				attachments,
				{
					audio: modelsStore.props.modelSupportsAudio(effectiveModel),
					vision: modelsStore.props.modelSupportsVision(effectiveModel)
				},
				IMAGE.MAX_MEGAPIXELS
			)
		};
	}

	private extractBase64Attachments(result: string): {
		cleanedResult: string;
		attachments: DatabaseMessageExtra[];
	} {
		if (!result.trim()) {
			return { attachments: [], cleanedResult: result };
		}

		const lines = result.split(NEWLINE);
		const attachments: DatabaseMessageExtra[] = [];

		let attachmentIndex = 0;

		const cleanedLines = lines.map((line) => {
			const trimmedLine = line.trim();
			const match = trimmedLine.match(DATA_URI_BASE64_REGEX);

			if (!match) {
				return line;
			}

			const mimeType = match[1].toLowerCase();
			const base64Data = match[2];

			if (!base64Data) {
				return line;
			}

			attachmentIndex += 1;
			const name = this.buildAttachmentName(mimeType, attachmentIndex);

			if (mimeType.startsWith(MimeTypePrefix.IMAGE)) {
				attachments.push({
					base64Url: trimmedLine,
					name,
					refId: uuid(),
					type: AttachmentType.IMAGE
				});

				return `[Attachment saved: ${name}]`;
			}

			if (mimeType.startsWith(MimeTypePrefix.AUDIO)) {
				// audio extras hold the bare base64, the input_audio part has no room for a data URI
				attachments.push({
					base64Data,
					mimeType,
					name,
					type: AttachmentType.AUDIO
				});

				return `[Attachment saved: ${name}]`;
			}

			if (mimeType.startsWith(MimeTypePrefix.VIDEO)) {
				attachments.push({
					base64Data,
					mimeType,
					name,
					type: AttachmentType.VIDEO
				});

				return `[Attachment saved: ${name}]`;
			}

			return line;
		});

		return { attachments, cleanedResult: cleanedLines.join(NEWLINE) };
	}

	/**
	 * ChatService as the harness's inference client: one streamed completion
	 * per turn, its callbacks turned into events. Before each request the
	 * model is reminded of a context that fills up (see remindContextIfFull).
	 */
	private inferenceClient(params: {
		callbacks: AgenticFlowCallbacks;
		conversationId: string;
		flow: AgenticFlowState;
		model: string;
		options: AgenticFlowOptions;
		tools: OpenAIToolDefinition[];
	}): InferenceClient {
		const { callbacks, conversationId, flow, model: flowModel, options, tools: flowTools } = params;

		return {
			stream: ({ messages, signal, tools }) => {
				const events = createAsyncQueue<InferenceEvent>();

				// a response the server stopped at the end of the context did not fit: no answer
				let reachedContextEnd = false;
				// the most calls a streamed reply held, to say when all but the first were dropped
				let offeredCalls = 0;

				const send = async () => {
					await this.remindContextIfFull({
						chatTools: flow.chatTools,
						conversationId,
						lastToolResult: flow.lastToolResult,
						model: flowModel,
						// the harness's own history: a reminder appended here stays in later turns
						sessionMessages: messages as AgenticMessage[],
						tokens: flow.lastTimings
							? contextTokens(flow.lastTimings)
							: flow.chatTools.initialTokens,
						tools: flowTools,
						updateToolResultMessage: callbacks.updateToolResultMessage
					});
					flow.lastToolResult = null;

					await ChatService.sendMessage(
						messages as ApiChatMessageData[],
						{
							...options,
							onChunk: (chunk: string) =>
								events.push({ delta: chunk, type: InferenceEventType.TEXT }),
							onComplete: (
								_content: string,
								_reasoning?: string,
								timings?: ChatMessageTimings,
								_toolCalls?: string,
								finishReason?: string
							) => {
								if (!finishReason) return;

								events.push({ reason: finishReason, type: InferenceEventType.FINISH });
								reachedContextEnd =
									finishReason === COMPACTION.FINISH_CUT && fillsContext(timings, options.model);
							},
							onCompletionId: (id: string) =>
								events.push({ id, type: InferenceEventType.COMPLETION_ID }),
							onError: (error: Error) => {
								throw error;
							},
							onModel: (model: string) => events.push({ model, type: InferenceEventType.MODEL }),
							onReasoningChunk: (chunk: string) =>
								events.push({ delta: chunk, type: InferenceEventType.REASONING }),
							onTimings: (timings?: ChatMessageTimings, progress?: ChatMessagePromptProgress) => {
								if (timings) flow.lastTimings = timings;

								events.push({ progress, timings, type: InferenceEventType.TIMINGS });
							},
							onToolCallChunk: (serialized: string) => {
								try {
									const toolCalls = JSON.parse(serialized);
									const several = Array.isArray(toolCalls) && toolCalls.length > 1;

									if (several) offeredCalls = Math.max(offeredCalls, toolCalls.length);

									events.push({
										// Unless parallel tool calls are on, the request asks for one call per
										// reply; a template that still yields several keeps only the first, so
										// the model reads its result before it decides on the next call
										toolCalls:
											several && !options.parallelToolCalls ? toolCalls.slice(0, 1) : toolCalls,
										type: InferenceEventType.TOOL_CALLS
									});
								} catch {
									/* Ignore parse errors during streaming */
								}
							},
							stream: true,
							tools
						},
						conversationId,
						signal
					);

					if (offeredCalls > 1 && !options.parallelToolCalls) {
						console.info(
							`[AgenticStore] Running 1 of ${offeredCalls} tool calls, parallel tool calls are off`
						);
					}
				};

				send().then(
					() =>
						reachedContextEnd
							? events.fail(new ContextOverflowError(COMPACTION.CONTEXT_END_ERROR))
							: events.close(),
					(error: unknown) => events.fail(asContextOverflow(error))
				);

				return events;
			}
		};
	}

	/**
	 * Tells the model once per compaction epoch that the context is filling up:
	 * one line appended to the last message of the request. On a tool result the
	 * line is stored too, so the next request reads the same prefix and the
	 * server keeps its cache; a user message keeps its text as the user wrote it.
	 */
	private async remindContextIfFull(p: {
		chatTools: ChatToolFlowContext;
		conversationId: string;
		lastToolResult: { content: string; id: string } | null;
		model: string;
		sessionMessages: AgenticMessage[];
		tokens: number;
		tools: OpenAIToolDefinition[];
		updateToolResultMessage?: AgenticFlowCallbacks['updateToolResultMessage'];
	}): Promise<void> {
		const percent = Number(settingsStore.config.contextReminderPercent);

		if (p.chatTools.reminded || !settingsStore.config.chatToolsEnabled || !(percent > 0)) return;

		if (!p.tools.some((t) => t.function.name === BuiltInTool.BROWSER_COMPACT_CONVERSATION)) return;

		const total = this.contextSize(p.model);

		if (!total || p.tokens * 100 < percent * total) return;

		const last = p.sessionMessages[p.sessionMessages.length - 1];

		if (!last || (last.role !== MessageRole.USER && last.role !== MessageRole.TOOL)) return;

		const text = contextReminderText(p.tokens, total);

		last.content = appendTextToContent(last.content, text);
		p.chatTools.reminded = true;
		this.remindedEpochs.set(p.conversationId, p.chatTools.epoch);

		if (last.role === MessageRole.TOOL && p.lastToolResult && p.updateToolResultMessage) {
			await p.updateToolResultMessage(
				p.lastToolResult.id,
				appendTextToContent(p.lastToolResult.content, text) as string
			);
		}
	}

	/**
	 * Hands a task to a sub-agent: a chat of its own, under this flow's tool
	 * policy minus the tools a sub-agent does not get, that answers the task
	 * while this flow waits. Only its final answer comes back.
	 */
	private async runSubagent(
		args: Record<string, unknown>,
		ctx: {
			conversationId: string;
			sendInBackground?: AgenticFlowCallbacks['sendInBackground'];
			signal?: AbortSignal;
			toolCallId: string;
			toolPolicy?: AgenticToolPolicy;
		}
	): Promise<ToolExecutionResult> {
		const task = typeof args.task === 'string' ? args.task.trim() : '';

		if (!task) return { content: 'Error: the task is empty.', isError: true };

		if (!ctx.sendInBackground) {
			return { content: 'Error: sub-agents cannot run from here.', isError: true };
		}

		const title = subagentTitle(args.title, task);
		const disabledTools = [...(ctx.toolPolicy?.disabledTools ?? toolsStore.disabledTools)];

		for (const name of SUBAGENT_DISABLED_TOOLS) {
			const key = toolsStore.getPermissionKey(name) ?? `${ToolSource.BROWSER}:${name}`;

			if (!disabledTools.includes(key)) disabledTools.push(key);
		}

		const chat = await conversationsStore.createConversationInBackground(title, {
			policy: {
				disabledToolCategories: [
					...(ctx.toolPolicy?.disabledToolCategories ?? toolsStore.disabledToolCategories)
				],
				disabledTools
			}
		});

		this.subagentChats.set(ctx.toolCallId, chat.id);

		const reply = await ctx.sendInBackground(chat.id, subagentPrompt(task), ctx.signal);

		if (ctx.signal?.aborted) throw new DOMException('Stopped', 'AbortError');

		if (!reply) {
			return {
				content: JSON.stringify({
					conversation_id: chat.id,
					error: 'The sub-agent did not start.'
				}),
				isError: true
			};
		}

		const note = reply.error
			? `The sub-agent failed: ${reply.error}`
			: reply.stopped
				? 'The sub-agent was stopped before it finished.'
				: !reply.answer
					? 'The sub-agent ended without an answer.'
					: undefined;

		return {
			content: JSON.stringify({
				answer: reply.answer ? truncateSubagentAnswer(reply.answer) : null,
				conversation_id: chat.id,
				note,
				title
			}),
			isError: Boolean(reply.error)
		};
	}

	/**
	 * Waits up to `seconds`, ending early once the user queues a message.
	 * Throws an abort when the flow stops meanwhile.
	 */
	private async sleep(
		conversationId: string,
		seconds: number,
		signal?: AbortSignal
	): Promise<{ slept: number; woken: boolean }> {
		const start = performance.now();
		const end = start + seconds * 1000;
		const elapsed = () => Math.round((performance.now() - start) / 1000);

		while (true) {
			if (signal?.aborted) throw new DOMException('Stopped', 'AbortError');

			if (this.gates.hasPendingSteeringMessage(conversationId)) {
				return { slept: elapsed(), woken: true };
			}

			const left = end - performance.now();

			if (left <= 0) return { slept: elapsed(), woken: false };

			await new Promise((resolve) =>
				setTimeout(resolve, Math.min(left, AGENT_TOOLS.SLEEP_POLL_MS))
			);
		}
	}

	/**
	 * Run the `flow` hooks of the extensions and collect what they want run
	 * when the flow ends. A hook that throws is skipped.
	 */
	private startFlowHooks(conversationId: string): Array<() => void | Promise<void>> {
		const cleanups: Array<() => void | Promise<void>> = [];

		for (const hook of extensions.contributions('flow')) {
			try {
				const cleanup = hook({ conversationId });

				if (cleanup) cleanups.push(cleanup);
			} catch (err) {
				console.warn('[AgenticStore] A flow hook failed:', err);
			}
		}

		return cleanups;
	}

	/**
	 * The tools a flow under this policy offers the model, none when agentic
	 * is off. Server tools are fetched first: a disabled /tools endpoint stays
	 * disabled for the life of the server, so the tools panel is the only
	 * place that probes it again. The providers get their tools ready next,
	 * and the collection filters by the policy, so switching policies never
	 * makes a provider start over; a caller without a policy falls back to
	 * the global defaults.
	 */
	private async toolsFor(toolPolicy?: AgenticToolPolicy): Promise<OpenAIToolDefinition[]> {
		// a message sent right after the app opened still gets the extensions' tools and flow hooks
		await extensions.settled;

		if (
			!toolsStore.hasServerTools &&
			!toolsStore.loading &&
			!toolsStore.isToolsEndpointUnreachable
		) {
			await toolsStore.fetchServerTools();
		}

		if (!this.getConfig(settingsStore.config).enabled) return [];

		const disabledTools = new Set(toolPolicy?.disabledTools ?? toolsStore.disabledTools);
		const disabledToolCategories = new Set(
			toolPolicy?.disabledToolCategories ?? toolsStore.disabledToolCategories
		);

		for (const provider of toolsStore.providers) await provider.prepare?.();

		return toolsStore.getEnabledToolsForLLM(disabledTools, disabledToolCategories);
	}

	private updateSession(conversationId: string, update: Partial<AgenticSession>): void {
		const session = this.getSession(conversationId);

		this.sessions.set(conversationId, { ...session, ...update });
	}

	/** Media a tool made for the user alone, as attachments the chat shows and no request sends. */
	private userMediaAttachments(media: ToolUserMedia[], firstIndex: number): DatabaseMessageExtra[] {
		return media.map(({ data, mimeType: rawMimeType }, i) => {
			const mimeType = rawMimeType.toLowerCase();
			const name = this.buildAttachmentName(mimeType, firstIndex + i);

			if (mimeType.startsWith(MimeTypePrefix.IMAGE)) {
				// no refId: the model is not told about the image
				return {
					base64Url: createBase64DataUrl(mimeType, data),
					name,
					type: AttachmentType.IMAGE,
					userOnly: true
				};
			}

			if (mimeType.startsWith(MimeTypePrefix.VIDEO)) {
				return { base64Data: data, mimeType, name, type: AttachmentType.VIDEO };
			}

			return { base64Data: data, mimeType, name, type: AttachmentType.AUDIO, userOnly: true };
		});
	}
}

export const agenticStore = new AgenticStore();
