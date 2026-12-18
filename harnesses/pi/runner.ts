// One native Pi loop per task container. Python owns the local task tools.
import { createInterface } from 'node:readline';
import { runAgentLoop } from '@earendil-works/pi-agent-core';
import { createModels, createProvider } from '@earendil-works/pi-ai';
import { openAICompletionsApi } from '@earendil-works/pi-ai/api/openai-completions.lazy';

const reader = createInterface({input: process.stdin, crlfDelay: Infinity});
const lines = reader[Symbol.asyncIterator]();
const send = (obj) => process.stdout.write(JSON.stringify(obj) + '\n');
async function receive() {
  const {value, done} = await lines.next();
  if (done) throw Error('Python bridge disconnected');
  return JSON.parse(value);
}
let seq = 0;
async function rpc(type, extra) {
  const id = ++seq;
  send({type, id, ...extra});
  const reply = await receive();
  if (reply.type !== 'result' || reply.id !== id) throw Error('Bridge response mismatch');
  return reply;
}

const text = (m) => typeof m.content === 'string' ? m.content :
  m.content.filter(c => c.type === 'text').map(c => c.text).join('');
function history(m) {
  if (m.role === 'toolResult') return {role:'tool', name:m.toolName, tool_call_id:m.toolCallId, content:text(m)};
  const row = {role:m.role, content:text(m)};
  if (m.role === 'assistant') {
    const calls = m.content.filter(c => c.type === 'toolCall');
    if (calls.length) row.tool_calls = calls.map(c => ({
      id:c.id, type:'function', function:{name:c.name, arguments:JSON.stringify(c.arguments)}
    }));
  }
  return row;
}
async function run(init) {
  if (init.type !== 'init') throw Error('Expected init');
  const api = 'openai-completions';
  const provider = 'skill-rsi';
  const model = {id:init.model, name:init.model, provider, api, baseUrl:init.endpoint,
    input:['text'], reasoning:false, contextWindow:init.contextWindow, maxTokens:init.maxTokens,
    cost:{input:0, output:0, cacheRead:0, cacheWrite:0},
    compat:{supportsStrictMode:false, supportsStore:false, maxTokensField:'max_tokens',
      requiresToolResultName:true, supportsUsageInStreaming:true}};
  const models = createModels();
  models.setProvider(createProvider({id:provider, name:provider, baseUrl:init.endpoint,
    models:[model], api:openAICompletionsApi(),
    auth:{apiKey:{name:provider, resolve:async () => ({auth:{apiKey:init.apiKey}})}}}));
  const info = {steps:0, num_tool_calls:0, total_tokens:0, errors:0, timeouts:0, compactions:0};
  let reason = '', turnStart = Date.now(), request = 0;
  const tools = init.tools.map(({function:f}) => ({
    ...f, label:f.name,
    async execute(callId, args) {
      const r = await rpc('tool_call', {callId, name:f.name, args});
      if (r.status === 'timeout') info.timeouts++;
      if (r.status !== 'ok') throw Error(r.text);
      return {content:[{type:'text',text:r.text}], details:{}};
    }
  }));
  const config = {
    model, apiKey:init.apiKey, maxTokens:init.maxTokens, maxRetries:0,
    convertToLlm: messages => messages,
    toolExecution:'sequential',
    onPayload(payload) {
      if (++request !== info.steps + 1) throw Error('Duplicate model request');
      if (init.seed != null) Object.assign(payload, {
        temperature:1, top_p:1, top_k:-1, seed:(init.seed+request-1)%2147483647,
        chat_template_kwargs:{enable_thinking:false}
      });
      return payload;
    },
    finishTurn({message,toolResults}) {
      info.steps++;
      info.total_tokens = message.usage.totalTokens;
      info.num_tool_calls += toolResults.length;
      info.errors += toolResults.filter(t => t.isError).length;
      if (['error','aborted'].includes(message.stopReason))
        throw Error(message.errorMessage || message.stopReason);
      if (message.stopReason === 'length') reason = 'token_limit';
      else if (!toolResults.length && /<\/?tool_call(?:[>\s]|$)/i.test(text(message))) reason = 'unparsed_tool_call';
      else if (!toolResults.length || toolResults.some(t => ['finish','submit'].includes(t.toolName) && !t.isError))
        reason = 'finished';
      else if (info.timeouts > init.timeoutBudget) reason = 'timeout_limit';
      else if (info.steps >= init.maxSteps) reason = 'max_steps';
      if (reason) return {action:'end'};
    },
    async prepareNextTurn({context}) {
      if (!init.compaction) return;
      // Preserve Pi's tool declaration and the original prompt across compaction.
      const messages = context.messages;
      const first = messages.findIndex(m => m.role === 'user');
      const last = messages.findLastIndex(m => m.role === 'assistant');
      if (first < 0 || last <= first+1) return;
      const result = await rpc('compact', {tokens:info.total_tokens, step:info.steps});
      if (!result.summary) return;
      info.compactions++;
      return {context:{...context, messages:[
        ...messages.slice(0,first+1),
        {role:'user', content:'Workspace progress so far:\n'+result.summary, timestamp:Date.now()},
        ...messages.slice(last)
      ]}};
    }
  };
  const emit = e => {
    if (e.type === 'turn_start') turnStart = Date.now();
    if (e.type === 'turn_end') send({type:'event', kind:'turn', step:info.steps,
      elapsed:(Date.now()-turnStart)/1000, tokens:info.total_tokens, usage:e.message.usage,
      messages:[e.message,...e.toolResults].map(history), reason:reason || 'completed'});
  };
  await runAgentLoop(init.prompt.map(m => ({...m,timestamp:Date.now()})), {messages:[],tools},
    config, emit, undefined, models.streamSimple.bind(models));
  if (!reason || request !== info.steps) throw Error('Incomplete Pi loop');
  send({type:'done',finished:reason === 'finished',info:{...info,termination_reason:reason}});
}
try { await run(await receive()); }
catch (e) { send({type:'error',error:String(e.message).slice(0,450)}); process.exitCode=1; }
finally { reader.close(); process.stdin.pause(); }
