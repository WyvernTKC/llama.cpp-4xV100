<script lang="ts">
	// One question of decide with the probability of each option as a bar, the
	// picked one in the primary colour, and a warning when the options held
	// little of what the model wanted to write.

	import { TriangleAlert } from '@lucide/svelte';
	import { AGENT_TOOLS } from '#lib/constants/index.ts';
	import { DecideQuestionType } from '#lib/enums/index.ts';
	import type { DecideAnswer, DecideQuestion } from '#lib/utils/index.ts';

	interface Props {
		answer: DecideAnswer;
		question: DecideQuestion;
	}

	let { answer, question }: Props = $props();

	/** Up to this many options, the improbable ones show too. */
	const ALWAYS_SHOWN_OPTIONS = 6;

	const percent = (share: number) => `${Math.round(share * 100)}%`;

	const shown = $derived(
		question.options.filter(
			(option) =>
				question.options.length <= ALWAYS_SHOWN_OPTIONS ||
				answer.probabilities[option] !== undefined
		)
	);
	const hiddenCount = $derived(question.options.length - shown.length);
	const minPercent = percent(AGENT_TOOLS.DECIDE_MIN_PROBABILITY);
</script>

<div class="flex flex-col gap-1.5">
	<div class="text-body-sm break-words text-foreground/90">{question.question}</div>

	<ul class="flex flex-col gap-1 text-caption">
		{#each shown as option (option)}
			{@const probability = answer.probabilities[option]}
			{@const isAnswer = option === answer.answer}

			<li class="grid grid-cols-[minmax(0,2fr)_minmax(0,3fr)_2.75rem] items-center gap-2">
				<span
					class={['truncate', isAnswer ? 'font-medium text-foreground' : 'text-muted-foreground']}
					title={option}
				>
					{option}
				</span>

				<span aria-hidden="true" class="h-1.5 overflow-hidden rounded-full bg-muted">
					<span
						style:width={percent(probability ?? 0)}
						class={[
							'block h-full rounded-full',
							isAnswer ? 'bg-primary' : 'bg-muted-foreground/40'
						]}
					></span>
				</span>

				<span
					class={['text-right font-mono', isAnswer ? 'text-foreground' : 'text-muted-foreground']}
				>
					{probability === undefined ? `<${minPercent}` : percent(probability)}
				</span>
			</li>
		{/each}
	</ul>

	{#if hiddenCount > 0}
		<div class="text-caption text-muted-foreground">
			{hiddenCount} more below {minPercent}
		</div>
	{/if}

	{#if question.type === DecideQuestionType.SCORE && answer.score !== undefined}
		<div class="text-caption text-muted-foreground">
			Expected level {(answer.score + 1).toFixed(1)} of {question.options.length}
		</div>
	{/if}

	{#if answer.coverage !== undefined}
		<div class="flex items-start gap-1.5 text-caption text-fg-warning">
			<TriangleAlert class="mt-0.5 size-icon-xs shrink-0" />

			<span>
				Unreliable: only {percent(answer.coverage)} of the model's next word was one of these options.
			</span>
		</div>
	{/if}
</div>
