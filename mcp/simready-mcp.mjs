#!/usr/bin/env node
// SimReady Perplexity Agent: MCP server (stdio) for Perplexity Portable Computer, Local mode.
//
// One prompt -> setup_env finds the robot on NVIDIA SimReady Central, imports it and builds
// the environment that was described. pick_algorithm tests training configurations,
// train trains, evaluate_run and watch_policy check the result.
//
// Talks only to the local server (server/simready_server.py, 127.0.0.1). The server is the
// one that goes online, and only for search_assets / import_asset / setup_env.
import http from "node:http";
import { spawn } from "node:child_process";

const HOST = process.env.SIMREADY_HOST || "127.0.0.1";
const PORT = parseInt(process.env.SIMREADY_PORT || "5571", 10);

function api(method, path, body, timeoutMs){
  const data = body ? JSON.stringify(body) : null;
  return new Promise((resolve)=>{
    const req = http.request({ host: HOST, port: PORT, method, path, agent: new http.Agent({}),
      headers: { "Content-Type":"application/json", ...(data ? { "Content-Length": Buffer.byteLength(data) } : {}) } },
      (res)=>{ let b=""; res.on("data",d=>b+=d);
               res.on("end",()=>{ try{ resolve(JSON.parse(b)); }catch{ resolve({ error:"bad reply from the server", raw:b.slice(0,500) }); } }); });
    req.setTimeout(timeoutMs || 20000, ()=>req.destroy(new Error("timeout")));
    req.on("error", (e)=>resolve({ error:"the SimReady agent server is not running", detail:String(e.message||e),
      fix:"start it with server/start.sh" }));
    if (data) req.write(data);
    req.end();
  });
}

const keep = (o)=> Object.fromEntries(Object.entries(o).filter(([,v])=> v !== undefined && v !== null && v !== ""));

async function envField(){
  const o = await api("GET","/envs");
  const ids = Array.isArray(o.environments) ? o.environments.map(e=>e.id) : [];
  return ids.length ? { type:"string", description:"environment id (from setup_env or list_envs)", enum:ids }
                    : { type:"string", description:"environment id (from setup_env or list_envs)" };
}

async function buildTools(){
  const env = await envField();
  const none = { type:"object", properties:{} };
  const spec = {
    terrain:{ type:"string", enum:["flat","rough"], description:"flat ground, or rough terrain with slopes, steps and bumps (default flat)" },
    max_speed:{ type:"number", description:"top commanded walking speed in m/s, 0.2 to 3.0 (default 1.0)" },
    pushes:{ type:"boolean", description:"randomly push the robot during training so it learns to recover (default true)" } };
  return [
    { name:"setup_env", description:"THE MAIN TOOL. From one request, find the robot (already imported, or on NVIDIA SimReady Central), import it, and build the training environment that was described. ONLINE when the robot is not imported yet. Returns the environment id, what was read from the robot, the licence and the steps taken.",
      inputSchema:{ type:"object", properties:{ robot:{ type:"string", description:"the robot's name or search words, e.g. 'Lite3', 'X30', 'quadruped robot'" }, ...spec }, required:["robot"] } },
    { name:"search_assets", description:"Search NVIDIA SimReady Central (ONLINE): name, maker, type, licence, mass. Use when the user wants to see the choices before importing.",
      inputSchema:{ type:"object", properties:{ query:{ type:"string" }, limit:{ type:"integer", description:"default 5, max 10" } }, required:["query"] } },
    { name:"import_asset", description:"Download one SimReady asset by its url from search_assets (ONLINE) and read the robot from its USD. setup_env does this for you.",
      inputSchema:{ type:"object", properties:{ url:{ type:"string", description:"url exactly as returned by search_assets" }, max_mb:{ type:"integer" } }, required:["url"] } },
    { name:"list_assets", description:"Robots imported on this machine, with licence and whether each can be trained.", inputSchema:none },
    { name:"validate_asset", description:"Check an imported robot or object against NVIDIA's SimReady specification with the official simready-validate tool: is the USD file a valid SimReady Robotics-Prop or Robot-Body? Returns pass or fail per profile and the requirement ids that block it. A static file check, a few seconds, no GPU.",
      inputSchema:{ type:"object", properties:{ name:{ type:"string", description:"the imported asset's name from list_assets, or part of it" } }, required:["name"] } },
    { name:"list_envs", description:"Environments built so far: robot, terrain, speed, pushes and the training configuration each will use.", inputSchema:none },
    { name:"pick_algorithm", description:"Find the best training configuration for an environment by measurement: trains each PPO configuration for a short while and keeps the one with the highest reward. Takes a few minutes and needs a free GPU. Use for 'which algorithm is best', 'pick the best algorithm'.",
      inputSchema:{ type:"object", properties:{ env, trial_iterations:{ type:"integer", description:"iterations per trial (default 80)" } }, required:["env"] } },
    { name:"algorithm_report", description:"Progress or result of pick_algorithm: each configuration's reward and fall rate, and the winner.",
      inputSchema:{ type:"object", properties:{ env } } },
    { name:"train", description:"Train the robot in an environment with PPO. Uses the configuration pick_algorithm chose, or Isaac Lab's default for the terrain. ONE GPU job at a time.",
      inputSchema:{ type:"object", properties:{ env,
        iterations:{ type:"integer", description:"training iterations (default 600)" },
        num_envs:{ type:"integer", description:"simulated robots in parallel (default 4096)" },
        configuration:{ type:"string", enum:["compact","wide","wide_steady"], description:"override the configuration; omit to use the chosen one" },
        checkpoint:{ type:"string", description:"continue from a checkpoint: 'best' or a path" } }, required:["env"] } },
    { name:"training_status", description:"Progress of the running or latest training run: iteration, reward, fall rate, time left.", inputSchema:none },
    { name:"evaluate_run", description:"Judge a training run from its metrics: final reward, reward trend, share of episodes that fell or survived. Use for 'did it learn', 'is it good'.",
      inputSchema:{ type:"object", properties:{ log:{ type:"string", description:"log name; omit for the latest run" } } } },
    { name:"watch_policy", description:"LOOK at the trained robot: records it and returns a motion-trail PICTURE (a robot that walked appears as a row of copies, one that stood still appears once) with a measured motion verdict. About a minute; needs a free GPU.",
      inputSchema:{ type:"object", properties:{ env, checkpoint:{ type:"string", description:"'best' (default) or a path" } }, required:["env"] } },
    { name:"plan_scene", description:"Work out WITHOUT downloading anything which SimReady asset each part of a scene request would become (ONLINE search): for the robot and every object, the asset chosen, its size in metres, maker and licence, how sure the match is (imported, exact, likely, guess) and up to three alternatives. A table or bench for an arm is chosen at working height. Use it when a word is vague, when the user wants to see the choices first, or before a scene with many objects.",
      inputSchema:{ type:"object", properties:{
        robot:{ type:"string", description:"the robot's name or the user's words for it" },
        props:{ type:"array", items:{ type:"string" }, description:"one entry per kind of object, in the user's words; a count may lead, e.g. ['wooden table', '3 apples', 'mug']" },
        robot_on_furniture:{ type:"boolean" },
        pins:{ type:"object", description:"choices already made: {the item's words: url from the alternatives}" } }, required:["robot"] } },
    { name:"build_scene", description:"Build a simulation scene from ANY robot and ANY props: finds each one (already imported, or on NVIDIA SimReady Central, ONLINE), imports it, and lays them out: furniture on the floor, small objects on top of it, the robot beside it or on it. Works for arms, humanoids, quadrupeds and grippers. Can also CHANGE an existing scene (add, remove or swap objects). Then, by itself, it TESTS the scene (PASS or FAIL with each check and a picture) and, if it passed, OPENS the live 3D viewer in the browser. One call does all three; about a minute; needs a free GPU. Returns the scene id, what each word was matched to and how sure, where everything was placed, the test and the viewer link.",
      inputSchema:{ type:"object", properties:{
        robot:{ type:"string", description:"the robot's name or search words, e.g. 'SO-101', 'Lite3', 'Fanuc arm'. Leave out when changing a scene to keep its robot." },
        props:{ type:"array", items:{ type:"string" }, description:"objects to add, one entry per kind, in the user's words; a count may lead: ['stainless table', '2 torx screwdrivers', 'mug']" },
        robot_on_furniture:{ type:"boolean", description:"true = put the robot ON the table (for arms). Default false: on the floor beside it." },
        scene:{ type:"string", description:"change THIS scene (id from build_scene or list_scenes) instead of starting a new one: keeps its robot and objects" },
        remove:{ type:"array", items:{ type:"string" }, description:"with scene: objects to take out, in the user's words, e.g. ['screwdriver']" },
        pins:{ type:"object", description:"the user's choices from plan_scene: {the item's words: url}" },
        auto:{ type:"boolean", description:"false = only build; do not test or open the viewer. Default true." } } } },
    { name:"test_scene", description:"Launch a built scene in the simulator and test it: holds the robot in its default pose and checks that the scene loads, nothing blows up, the robot holds its pose and every object stays where it was put. Returns PASS or FAIL with each check, and a PICTURE of the settled scene. About half a minute; needs a free GPU.",
      inputSchema:{ type:"object", properties:{ scene:{ type:"string", description:"scene id from build_scene or list_scenes" }, steps:{ type:"integer", description:"simulation steps (default 300)" } }, required:["scene"] } },
    { name:"view_scene", description:"Launch a built scene with the live 3D web viewer. Returns the viewer link. Runs until stop_job.",
      inputSchema:{ type:"object", properties:{ scene:{ type:"string" } }, required:["scene"] } },
    { name:"list_scenes", description:"Scenes built so far: the robot and props in each.", inputSchema:none },
    { name:"job_status", description:"Is the GPU busy, and with what.", inputSchema:none },
    { name:"stop_job", description:"Stop the running training, trials or recording and free the GPU.", inputSchema:none },
  ];
}

async function watch(a){
  const rec = await api("POST","/record", keep({ env:a.env, checkpoint:a.checkpoint }));
  if (rec.error) return rec;
  const until = Date.now() + 150000;
  let st;
  do { await new Promise(s=>setTimeout(s, 2500)); st = await api("GET","/status"); } while (st.running && Date.now() < until);
  if (st.running) return { error:"the recording did not finish within 150 s" };
  const t = await api("GET","/trail", null, 130000);
  if (t.error) return t;
  const img = t.image_jpeg_base64; delete t.image_jpeg_base64;
  t.how_to_read_the_picture = "Six moments are overlaid. A ROW OF COPIES of a robot spread along the floor = it walked. ONE sharp copy = it stood in place. A robot lying on the floor = it fell.";
  return { __content: [ { type:"text", text: JSON.stringify(t, null, 1) }, { type:"image", data: img, mimeType:"image/jpeg" } ] };
}

// The live viewer holds the one GPU slot. Close it before another scene job starts.
async function closeViewer(){
  const st = await api("GET","/status");
  if (st && st.running && st.kind === "scene-view"){ await api("POST","/stop", {}); await new Promise(r=>setTimeout(r, 2000)); return true; }
  return false;
}

// Open a link in the desktop's browser, when there is a desktop.
function openInBrowser(url){
  if (process.env.SIMREADY_NO_BROWSER || !(process.env.DISPLAY || process.env.WAYLAND_DISPLAY)) return false;
  try { const c = spawn("xdg-open", [url], { detached:true, stdio:"ignore" }); c.on("error", ()=>{}); c.unref(); return true; } catch { return false; }
}

// Build, then test, then open the live viewer: one request does all three.
async function buildScene(a){
  const b = await api("POST","/scene/build", keep({ robot:a.robot, props:a.props, robot_on_furniture:a.robot_on_furniture,
                                                    scene:a.scene, remove:a.remove, pins:a.pins }), 1500000);
  if (b.error || !b.scene || a.auto === false) return b;
  delete b.next;
  const out = { ...b };
  const t = await testScene({ scene:b.scene });
  let img = null;
  if (t.__content){ out.test = JSON.parse(t.__content[0].text); img = t.__content[1]; } else out.test = t;
  if (out.test.error || out.test.verdict !== "PASS"){ out.viewer = { skipped:"the test did not pass, so the viewer was not opened" }; }
  else {
    const v = await viewScene({ scene:b.scene });
    out.viewer = v.error ? v : { viewer_url:v.viewer_url, viewer_ready:v.viewer_ready, opened_in_browser: v.viewer_ready ? openInBrowser(v.viewer_url) : false, note:"runs until stop_job" };
  }
  const content = [ { type:"text", text: JSON.stringify(out, null, 1) } ];
  if (img) content.push(img);
  return { __content: content };
}

// Start the scene test, wait for it, then return the checks with the picture.
async function testScene(a){
  await closeViewer();
  const s = await api("POST","/scene/test", keep({ scene:a.scene, steps:a.steps }));
  if (s.error) return s;
  const until = Date.now() + 300000;
  let st;
  do { await new Promise(r=>setTimeout(r, 2500)); st = await api("GET","/status"); } while (st.running && Date.now() < until);
  if (st.running) return { error:"the scene test did not finish within 5 minutes" };
  const r = await api("GET","/scene/report?scene="+encodeURIComponent(a.scene), null, 130000);
  if (r.error) return r;
  const img = r.image_jpeg_base64; delete r.image_jpeg_base64;
  if (!img) return r;
  return { __content: [ { type:"text", text: JSON.stringify(r, null, 1) }, { type:"image", data: img, mimeType:"image/jpeg" } ] };
}

// Start the viewer and wait until its page answers, so the link works when it is handed over.
async function viewScene(a){
  await closeViewer();
  const s = await api("POST","/scene/view", keep({ scene:a.scene }));
  if (s.error || !s.viewer_url) return s;
  const until = Date.now() + 90000;
  while (Date.now() < until){
    const ok = await new Promise((resolve)=>{ const rq = http.get(s.viewer_url.replace("localhost","127.0.0.1"), (res)=>{ res.resume(); resolve(res.statusCode === 200); }); rq.setTimeout(1500, ()=>rq.destroy(new Error("timeout"))); rq.on("error", ()=>resolve(false)); });
    if (ok){ s.viewer_ready = true; return s; }
    // the viewer process ended before its page came up: say why instead of waiting
    const st = await api("GET","/status");
    if (st && st.running === false){
      const why = await api("GET","/scene/view/result");
      const reason = (why && why.error) || "see the log";
      return { error: "the viewer stopped while starting: " + reason, log: s.log,
               fix: /viser/.test(reason) ? "install the viewer package in the Isaac Lab environment: uv pip install viser" : undefined };
    }
    await new Promise(r=>setTimeout(r, 1500));
  }
  s.viewer_ready = false;
  return s;
}

async function call(name, a){
  a = a || {};
  if (name==="setup_env") return api("POST","/setup", keep({ robot:a.robot, terrain:a.terrain, max_speed:a.max_speed, pushes:a.pushes }), 1500000);
  if (name==="search_assets") return api("GET","/assets/search?q="+encodeURIComponent(a.query||"")+"&limit="+encodeURIComponent(a.limit||5), null, 70000);
  if (name==="import_asset") return api("POST","/assets/import", keep({ url:a.url, max_mb:a.max_mb }), 1500000);
  if (name==="list_assets") return api("GET","/assets");
  if (name==="validate_asset") return api("GET","/assets/validate?name="+encodeURIComponent(a.name||""), null, 700000);
  if (name==="list_envs") return api("GET","/envs");
  if (name==="pick_algorithm") return api("POST","/algorithm/pick", keep({ env:a.env, trial_iterations:a.trial_iterations }));
  if (name==="algorithm_report") return api("GET","/algorithm"+(a.env ? "?env="+encodeURIComponent(a.env) : ""));
  if (name==="train") return api("POST","/train", keep({ env:a.env, iterations:a.iterations, num_envs:a.num_envs, preset:a.configuration, checkpoint:a.checkpoint }));
  if (name==="training_status"){ const t = await api("GET","/training"); delete t.reward_curve; return t; }
  if (name==="evaluate_run") return api("GET","/training"+(a.log ? "?log="+encodeURIComponent(a.log) : ""));
  if (name==="watch_policy") return watch(a);
  if (name==="plan_scene") return api("POST","/scene/plan", keep({ robot:a.robot, props:a.props, robot_on_furniture:a.robot_on_furniture, pins:a.pins }), 300000);
  if (name==="build_scene") return buildScene(a);
  if (name==="test_scene") return testScene(a);
  if (name==="view_scene") return viewScene(a);
  if (name==="list_scenes") return api("GET","/scenes");
  if (name==="job_status") return api("GET","/status");
  if (name==="stop_job") return api("POST","/stop",{});
  return { error:"unknown tool "+name };
}

const send = o => process.stdout.write(JSON.stringify(o)+"\n");
let buf="";
process.stdin.on("data", async d => {
  buf += d.toString(); let i;
  while((i = buf.indexOf("\n")) >= 0){
    const line = buf.slice(0,i).trim(); buf = buf.slice(i+1);
    if(!line) continue;
    let m; try{ m = JSON.parse(line); }catch{ continue; }
    const { id, method, params } = m;
    if(method==="initialize") send({jsonrpc:"2.0",id,result:{protocolVersion:"2024-11-05",capabilities:{tools:{}},serverInfo:{name:"simready",version:"1.1.0"}}});
    else if(method==="tools/list") send({jsonrpc:"2.0",id,result:{tools: await buildTools()}});
    else if(method==="tools/call"){
      const r = await call(params&&params.name, params&&params.arguments);
      if (r && r.__content) send({jsonrpc:"2.0",id,result:{content:r.__content}});
      else send({jsonrpc:"2.0",id,result:{content:[{type:"text",text: JSON.stringify(r, null, 1)}], isError: !!(r && r.error)}}); }
    else if(method==="ping") send({jsonrpc:"2.0",id,result:{}});
    else if(method && method.startsWith("notifications/")){ /* no response */ }
    else if(id!==undefined) send({jsonrpc:"2.0",id,error:{code:-32601,message:"method not found: "+method}});
  }
});
process.stdin.on("end", ()=>process.exit(0));
process.stdin.resume();
