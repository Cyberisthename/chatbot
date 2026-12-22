const assert = require("assert");
const brain = require("./brain.js");

function ask(text, state) {
  return brain.respond(text, state || brain.emptyState(), new Date("2026-12-22T15:04:00"));
}

let state = brain.emptyState();

let result = ask("Jarvis, what time is it?", state);
assert.equal(result.unanswered, false);
assert.match(result.text, /It is /);

result = ask("what is 18 * 7", state);
assert.equal(result.text, "126.");

result = ask("12 miles to km", state);
assert.match(result.text, /19\.312128 km/);

result = ask("my name is Alex", state);
state = result.state;
assert.equal(state.userName, "Alex");
assert.match(result.text, /Alex/);

result = ask("remember that the workshop code is 19", state);
state = result.state;
result = ask("what is the workshop code", state);
assert.match(result.text, /19/);

result = ask("note buy solder", state);
state = result.state;
assert.deepEqual(state.notes, ["buy solder"]);

result = ask("remind me in 10 minutes to stretch", state);
state = result.state;
assert.equal(state.reminders.length, 1);
assert.equal(state.reminders[0].text, "stretch");

const due = brain.dueReminders(state, state.reminders[0].due + 1);
assert.equal(due.due.length, 1);
assert.equal(due.state.reminders[0].done, true);

result = ask("who wrote a mystery novel on mars", state);
assert.equal(result.unanswered, true);

result = ask("open javascript:alert(1)", state);
assert.equal(result.action, null);

console.log("jarvis desktop brain: ok");
