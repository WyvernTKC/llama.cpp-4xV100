// The decide block: every option with its probability, a warning on an answer
// the options hardly covered, and a row per item when there are several.

import {
	decideErrorSection,
	decideItemsSection,
	decideSection
} from '../stories/chat/messages/fixtures';
import ChatMessageToolCallBlockDecide from '#lib/components/app/chat/ChatMessages/ChatMessage/ChatMessageToolCall/ChatMessageToolCallBlockDecide.svelte';
import { tick } from 'svelte';
import { describe, expect, it } from 'vitest';
import { render } from 'vitest-browser-svelte';

const text = () => document.body.textContent?.replace(/\s+/g, ' ') ?? '';

async function show(section: typeof decideSection) {
	render(ChatMessageToolCallBlockDecide, { isStreaming: false, open: true, section });
	await tick();
}

describe('decide block', () => {
	it('shows each question with the probability of its options', async () => {
		await show(decideSection);

		expect(text()).toContain('Which team should handle this?');
		expect(text()).toMatch(/billing\s*98%/);
		expect(text()).toMatch(/shipping\s*<1%/);
		expect(text()).toContain('Expected level 3.1 of 4');
	});

	it('warns only on the answer with a low coverage', async () => {
		await show(decideSection);

		expect(text().match(/Unreliable/g)).toHaveLength(1);
		expect(text()).toContain('only 31%');
	});

	it('lists several items and opens one to its bars', async () => {
		await show(decideItemsSection);

		const rows = [...document.querySelectorAll<HTMLButtonElement>('li > button')];

		expect(rows).toHaveLength(3);
		expect(rows[1].querySelector('[aria-label="Unreliable answer"]')).not.toBeNull();
		expect(text()).toContain('3 of 12 items');
		expect(text()).not.toContain('Which team');

		rows[1].click();
		await tick();

		expect(rows[1].getAttribute('aria-expanded')).toBe('true');
		expect(text()).toMatch(/technical\s*59%/);
	});

	it('shows why a call failed', async () => {
		await show(decideErrorSection);

		expect(text()).toContain('does not support image input');
	});
});
