/** The browser's WebSocket, with the server's side in the hands of the test. */
export class FakeWebSocket {
	static instances: FakeWebSocket[] = [];

	/** The socket opened last. */
	static get last(): FakeWebSocket {
		return FakeWebSocket.instances.at(-1)!;
	}

	closed = false;
	onclose: ((event: { code: number }) => void) | null = null;
	onmessage: ((event: { data: string }) => void) | null = null;
	sent: Record<string, unknown>[] = [];

	/** Types of the events sent, oldest first. */
	get sentTypes(): unknown[] {
		return this.sent.map(({ type }) => type);
	}

	close(): void {
		this.closed = true;
	}

	constructor(public url: string) {
		FakeWebSocket.instances.push(this);
	}

	/** The server (or the browser, on a refused upgrade) closes the socket. */
	drop(code = 1006): void {
		this.onclose?.({ code });
	}

	/** An event from the server. */
	emit(event: Record<string, unknown>): void {
		this.onmessage?.({ data: JSON.stringify(event) });
	}

	send(data: string): void {
		this.sent.push(JSON.parse(data));
	}
}
