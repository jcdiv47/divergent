// The app at a server that takes everything a device can change, for the tests of those pages (src/agent.ts `offered`).
import { offered } from "../src/agent";
import "../App";

offered.set(["bots", "rooms", "memory", "models", "usage", "vault", "skills", "mcp", "ssh", "tools", "always"]);
