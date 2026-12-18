// Run with node src/test_web_ui.cjs. Exercise the actual inline script with a fake transport.
const assert = require('node:assert/strict');
const vm = require('node:vm');
const html = require('node:fs').readFileSync(__dirname + '/web_ui.html','utf8');
const source = html.split('<script>')[1].split('</script>')[0];
const elements = {};
const queue = [];
const context = vm.createContext({
  document: {getElementById: id => elements[id] ??= {}}, console,
  request: (path,data) => new Promise(resolve => queue.push({path,data,resolve}))
});
const run = text => vm.runInContext(text,context);
run(source.replace(/init\(\);\s*$/, ''));
run('api = request; renderMoves = renderAll = renderBoard = renderCoachFeed = () => {};');
const tick = () => new Promise(resolve => setImmediate(resolve));
const state = generation => ({generation, history:[{ply:1,by:'stockfish'}]});
(async () => {
  run("$('autoCoachSelect').value='every'; $('sideSelect').value='black'");
  const start = elements.newGameBtn.onclick();
  queue.shift().resolve(state(1));
  await start;
  const old = queue.shift();
  assert.equal(old.data.ply,1);
  const restart = elements.newGameBtn.onclick();
  queue.shift().resolve(state(2));
  await restart;
  old.resolve({generation:1,ply:1,coach:{text:'stale'}});
  await tick();
  assert.equal(run("game.history[0].coach"),undefined);
  const opening = queue.shift();
  assert.equal(opening.data.generation,2);
  opening.resolve({generation:2,ply:1,coach:{text:'current'}});
  await tick();
  assert.equal(run("game.history[0].coach.text"),"current");
  run("game.history.push({by:'human',ply:2,grade:{needs_tactical_coach:true}},{by:'stockfish',ply:3}); autoComment(2)");
  for (const ply of [2,3]) {
    const job = queue.shift();
    assert.equal(job.data.ply,ply);
    job.resolve({generation:2,ply,grade:{needs_tactical_coach:true},coach:{text:'ok'}});
    await tick();
  }
  run("game.history.forEach(h=>delete h.coach); $('autoCoachSelect').value='manual';autoComment(1)");
  assert.equal(queue.length,0);
  run("$('autoCoachSelect').value='mistakes';autoComment(1)");
  assert.equal(queue.length,1);
  queue.shift().resolve({generation:2,ply:2,coach:{text:'mistake'}});
  await tick();
  assert.equal(run("coachQueue.length"),0);
  assert.equal(queue.length,0);
  console.log('Passed opening, restart, delayed response, both sides, manual and mistakes modes');
})().catch(err => {console.error(err);process.exitCode=1});

