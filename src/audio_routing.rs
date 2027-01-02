//! FieldLog Context-Aware Modular Audio Routing & In-App Updater.
//!
//! Integrates:
//! 1. Audio Hijack-inspired modular DAG audio pipeline (cycle detection, typed ports, presets)
//! 2. BlackHole-inspired zero-latency virtual audio buses (2ch–256ch, 8kHz–768kHz) + CoreAudio discovery
//! 3. Google Maps-inspired adaptive ML volume & priority voice ducking controller
//! 4. In-app version check & self-update trigger for FieldLog.app

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, RwLock};

pub const SUPPORTED_CHANNELS: &[u32] = &[1, 2, 4, 8, 16, 32, 64, 128, 256];
pub const SUPPORTED_SAMPLE_RATES: &[u32] = &[
    8000, 16000, 22050, 44100, 48000, 88200, 96000, 176400, 192000, 384000, 768000,
];

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodePort {
    pub name: String,
    pub direction: String, // "in" | "out"
    pub port_type: String, // "audio" | "sidechain" | "telemetry"
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodePosition {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioNode {
    pub node_id: String,
    pub node_type: String,
    pub category: String,
    pub label: String,
    pub params: serde_json::Map<String, Value>,
    pub position: NodePosition,
    pub bypassed: bool,
    pub inputs: Vec<NodePort>,
    pub outputs: Vec<NodePort>,
    pub rms_db: f64,
    pub peak_db: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioConnection {
    pub connection_id: String,
    pub source_node: String,
    pub source_port: String,
    pub target_node: String,
    pub target_port: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VirtualBus {
    pub bus_id: String,
    pub name: String,
    pub channels: u32,
    pub sample_rate: u32,
    pub ring_capacity_frames: u32,
    pub latency_ms: f64,
    pub rms_db: f64,
    pub clients: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveContext {
    pub ambient_spl_db: f64,
    pub low_band_noise_ratio: f64,
    pub mid_band_noise_ratio: f64,
    pub high_band_noise_ratio: f64,
    pub speed_kmh: f64,
    pub activity: String, // stationary | focused_work | walking | running | driving | transit | in_call
    pub weather_noise_index: f64,
    pub traffic_density: f64,
    pub guidance_active: bool,
    pub guidance_priority: f64,
    pub calendar_in_meeting: bool,
}

impl Default for AdaptiveContext {
    fn default() -> Self {
        Self {
            ambient_spl_db: 44.0,
            low_band_noise_ratio: 0.35,
            mid_band_noise_ratio: 0.40,
            high_band_noise_ratio: 0.25,
            speed_kmh: 0.0,
            activity: "focused_work".to_string(),
            weather_noise_index: 0.0,
            traffic_density: 0.0,
            guidance_active: false,
            guidance_priority: 0.0,
            calendar_in_meeting: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AdaptiveDecision {
    pub target_gain_db: f64,
    pub smoothed_gain_db: f64,
    pub ducking_db: f64,
    pub effective_gain_db: f64,
    pub estimated_output_spl_db: f64,
    pub snr_margin_db: f64,
    pub ml_residual_db: f64,
    pub hearing_limiter_engaged: bool,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnlineMlState {
    pub weights: Vec<f64>,
    pub updates_count: u64,
    pub learning_rate: f64,
}

impl Default for OnlineMlState {
    fn default() -> Self {
        Self {
            weights: vec![0.0; 10],
            updates_count: 0,
            learning_rate: 0.22,
        }
    }
}

impl OnlineMlState {
    fn features(ctx: &AdaptiveContext) -> [f64; 10] {
        let norm_spl = ((ctx.ambient_spl_db - 30.0) / 70.0).clamp(0.0, 1.0);
        let norm_speed = (ctx.speed_kmh / 130.0).clamp(0.0, 1.0);
        let is_driving = if ctx.activity == "driving" { 1.0 } else { 0.0 };
        let is_moving = if matches!(ctx.activity.as_str(), "walking" | "running" | "transit") {
            1.0
        } else {
            0.0
        };
        let is_focused = if matches!(ctx.activity.as_str(), "focused_work" | "in_call") {
            1.0
        } else {
            0.0
        };
        [
            1.0,
            norm_spl,
            norm_spl * norm_spl,
            ctx.low_band_noise_ratio,
            ctx.mid_band_noise_ratio,
            norm_speed,
            ctx.weather_noise_index,
            ctx.traffic_density,
            is_driving + 0.5 * is_moving,
            is_focused + if ctx.calendar_in_meeting { 0.5 } else { 0.0 },
        ]
    }

    pub fn predict(&self, ctx: &AdaptiveContext) -> f64 {
        let f = Self::features(ctx);
        let raw: f64 = self.weights.iter().zip(f.iter()).map(|(w, x)| w * x).sum();
        raw.clamp(-12.0, 12.0)
    }

    pub fn update(&mut self, ctx: &AdaptiveContext, target_residual_db: f64) -> f64 {
        let f = Self::features(ctx);
        let pred = self.predict(ctx);
        let err = target_residual_db - pred;
        let norm_sq: f64 = f.iter().map(|x| x * x).sum::<f64>().max(1e-6);
        let step = self.learning_rate * err / norm_sq;
        for (w, x) in self.weights.iter_mut().zip(f.iter()) {
            *w += step * x;
        }
        self.updates_count += 1;
        err
    }
}

#[derive(Debug, Clone)]
pub struct AudioRoutingState {
    pub active_preset: String,
    pub sample_rate: u32,
    pub channels: u32,
    pub nodes: Vec<AudioNode>,
    pub connections: Vec<AudioConnection>,
    pub buses: Vec<VirtualBus>,
    pub context: AdaptiveContext,
    pub ml: OnlineMlState,
    pub smoothed_gain_db: f64,
    pub smoothed_duck_db: f64,
    pub last_decision: AdaptiveDecision,
}

pub type SharedAudioRouter = Arc<RwLock<AudioRoutingState>>;

pub fn new_shared_audio_router() -> SharedAudioRouter {
    let mut state = AudioRoutingState {
        active_preset: "fieldlog_voice_music".to_string(),
        sample_rate: 48000,
        channels: 2,
        nodes: Vec::new(),
        connections: Vec::new(),
        buses: vec![
            VirtualBus {
                bus_id: "blackhole_2ch".to_string(),
                name: "BlackHole 2ch (FieldLog Main)".to_string(),
                channels: 2,
                sample_rate: 48000,
                ring_capacity_frames: 16384,
                latency_ms: 0.0,
                rms_db: -18.4,
                clients: vec!["FieldLog Mic".to_string(), "FieldLog AI Voice".to_string()],
            },
            VirtualBus {
                bus_id: "blackhole_16ch".to_string(),
                name: "BlackHole 16ch (Multi-App Capture)".to_string(),
                channels: 16,
                sample_rate: 48000,
                ring_capacity_frames: 16384,
                latency_ms: 0.0,
                rms_db: -22.1,
                clients: vec!["Spotify / Music".to_string(), "FieldLog Recorder".to_string()],
            },
            VirtualBus {
                bus_id: "blackhole_64ch".to_string(),
                name: "BlackHole 64ch (Studio 96kHz)".to_string(),
                channels: 64,
                sample_rate: 96000,
                ring_capacity_frames: 32768,
                latency_ms: 0.0,
                rms_db: -48.0,
                clients: vec![],
            },
        ],
        context: AdaptiveContext::default(),
        ml: OnlineMlState::default(),
        smoothed_gain_db: 0.0,
        smoothed_duck_db: 0.0,
        last_decision: AdaptiveDecision {
            target_gain_db: 0.0,
            smoothed_gain_db: 0.0,
            ducking_db: 0.0,
            effective_gain_db: 0.0,
            estimated_output_spl_db: 65.0,
            snr_margin_db: 21.0,
            ml_residual_db: 0.0,
            hearing_limiter_engaged: false,
            reason: "focused_work baseline".to_string(),
        },
    };
    state.load_preset("fieldlog_voice_music");
    Arc::new(RwLock::new(state))
}

fn make_port(name: &str, direction: &str, port_type: &str) -> NodePort {
    NodePort {
        name: name.to_string(),
        direction: direction.to_string(),
        port_type: port_type.to_string(),
    }
}

pub fn build_node(
    node_id: &str,
    node_type: &str,
    label: Option<&str>,
    params: Option<serde_json::Map<String, Value>>,
    x: f64,
    y: f64,
) -> Result<AudioNode, String> {
    let mut p = params.unwrap_or_default();
    let (category, inputs, outputs, default_rms) = match node_type {
        "app_source" => {
            p.entry("app_name").or_insert_with(|| json!("System Audio"));
            p.entry("gain_db").or_insert_with(|| json!(0.0));
            ("source", vec![], vec![make_port("out", "out", "audio")], -16.2)
        }
        "mic_sensor" => {
            p.entry("calibration_offset_db").or_insert_with(|| json!(0.0));
            ("source", vec![], vec![make_port("out", "out", "audio"), make_port("telemetry", "out", "telemetry")], -24.5)
        }
        "virtual_bus_in" => {
            p.entry("bus_id").or_insert_with(|| json!("blackhole_2ch"));
            ("routing", vec![], vec![make_port("out", "out", "audio")], -18.0)
        }
        "virtual_bus_out" => {
            p.entry("bus_id").or_insert_with(|| json!("blackhole_2ch"));
            ("routing", vec![make_port("in", "in", "audio")], vec![make_port("thru", "out", "audio")], -18.0)
        }
        "gain" => {
            p.entry("gain_db").or_insert_with(|| json!(0.0));
            p.entry("mute").or_insert_with(|| json!(false));
            ("processor", vec![make_port("in", "in", "audio")], vec![make_port("out", "out", "audio")], -15.4)
        }
        "eq_3band" => {
            p.entry("low_db").or_insert_with(|| json!(0.0));
            p.entry("mid_db").or_insert_with(|| json!(1.5));
            p.entry("high_db").or_insert_with(|| json!(1.0));
            ("processor", vec![make_port("in", "in", "audio")], vec![make_port("out", "out", "audio")], -14.8)
        }
        "compressor" => {
            p.entry("threshold_db").or_insert_with(|| json!(-16.0));
            p.entry("ratio").or_insert_with(|| json!(4.0));
            p.entry("makeup_db").or_insert_with(|| json!(1.5));
            ("processor", vec![make_port("in", "in", "audio")], vec![make_port("out", "out", "audio")], -13.9)
        }
        "adaptive_volume" => {
            p.entry("enabled").or_insert_with(|| json!(true));
            p.entry("sidechain_duck_enabled").or_insert_with(|| json!(true));
            p.entry("manual_trim_db").or_insert_with(|| json!(0.0));
            (
                "processor",
                vec![make_port("in", "in", "audio"), make_port("sidechain", "in", "sidechain")],
                vec![make_port("out", "out", "audio")],
                -15.0,
            )
        }
        "mixer" => {
            p.entry("gain_a_db").or_insert_with(|| json!(0.0));
            p.entry("gain_b_db").or_insert_with(|| json!(-2.0));
            p.entry("master_db").or_insert_with(|| json!(0.0));
            (
                "processor",
                vec![
                    make_port("in_a", "in", "audio"),
                    make_port("in_b", "in", "audio"),
                    make_port("in_c", "in", "audio"),
                ],
                vec![make_port("out", "out", "audio")],
                -12.6,
            )
        }
        "system_output" => {
            p.entry("device_name").or_insert_with(|| json!("CoreAudio Output"));
            p.entry("limiter_enabled").or_insert_with(|| json!(true));
            ("output", vec![make_port("in", "in", "audio")], vec![], -12.1)
        }
        _ => return Err(format!("Unknown node_type '{node_type}'")),
    };

    Ok(AudioNode {
        node_id: node_id.to_string(),
        node_type: node_type.to_string(),
        category: category.to_string(),
        label: label.unwrap_or(node_id).to_string(),
        params: p,
        position: NodePosition { x, y },
        bypassed: false,
        inputs,
        outputs,
        rms_db: default_rms,
        peak_db: default_rms + 3.5,
    })
}

impl AudioRoutingState {
    pub fn load_preset(&mut self, preset_id: &str) {
        self.active_preset = preset_id.to_string();
        self.nodes.clear();
        self.connections.clear();

        let add = |nodes: &mut Vec<AudioNode>, id: &str, ty: &str, label: &str, params: Value, x: f64, y: f64| {
            let map = params.as_object().cloned();
            if let Ok(n) = build_node(id, ty, Some(label), map, x, y) {
                nodes.push(n);
            }
        };

        let wire = |conns: &mut Vec<AudioConnection>, sn: &str, sp: &str, tn: &str, tp: &str| {
            conns.push(AudioConnection {
                connection_id: format!("{sn}:{sp}->{tn}:{tp}"),
                source_node: sn.to_string(),
                source_port: sp.to_string(),
                target_node: tn.to_string(),
                target_port: tp.to_string(),
            });
        };

        match preset_id {
            "adaptive_driving" => {
                add(&mut self.nodes, "spotify_src", "app_source", "Spotify Music", json!({"app_name": "Spotify"}), 40.0, 60.0);
                add(&mut self.nodes, "bh2_out", "virtual_bus_out", "BlackHole 2ch Out", json!({"bus_id": "blackhole_2ch"}), 280.0, 60.0);
                add(&mut self.nodes, "bh2_in", "virtual_bus_in", "BlackHole 2ch In", json!({"bus_id": "blackhole_2ch"}), 520.0, 60.0);
                add(&mut self.nodes, "car_eq", "eq_3band", "Cabin 3-Band EQ", json!({"low_db": 1.5, "mid_db": 1.0, "high_db": 2.0}), 760.0, 60.0);
                add(&mut self.nodes, "maps_nav", "app_source", "Maps / AI Guidance", json!({"app_name": "Google Maps"}), 520.0, 250.0);
                add(&mut self.nodes, "adaptive_ctrl", "adaptive_volume", "Adaptive Volume + Duck", json!({"enabled": true, "sidechain_duck_enabled": true}), 1000.0, 110.0);
                add(&mut self.nodes, "car_mix", "mixer", "Master Output Mixer", json!({"gain_a_db": 0.0, "gain_b_db": 1.5}), 1240.0, 150.0);
                add(&mut self.nodes, "sys_out", "system_output", "CoreAudio Output", json!({"device_name": "Car / Headphones"}), 1480.0, 150.0);

                wire(&mut self.connections, "spotify_src", "out", "bh2_out", "in");
                wire(&mut self.connections, "bh2_in", "out", "car_eq", "in");
                wire(&mut self.connections, "car_eq", "out", "adaptive_ctrl", "in");
                wire(&mut self.connections, "maps_nav", "out", "adaptive_ctrl", "sidechain");
                wire(&mut self.connections, "adaptive_ctrl", "out", "car_mix", "in_a");
                wire(&mut self.connections, "maps_nav", "out", "car_mix", "in_b");
                wire(&mut self.connections, "car_mix", "out", "sys_out", "in");

                self.context = AdaptiveContext {
                    ambient_spl_db: 68.0,
                    speed_kmh: 75.0,
                    activity: "driving".to_string(),
                    weather_noise_index: 0.25,
                    traffic_density: 0.45,
                    ..AdaptiveContext::default()
                };
            }
            "podcast_loopback" => {
                add(&mut self.nodes, "mic_in", "mic_sensor", "FieldLog Mic", json!({}), 40.0, 60.0);
                add(&mut self.nodes, "sys_music", "app_source", "System / Music", json!({"app_name": "Apple Music"}), 40.0, 240.0);
                add(&mut self.nodes, "bh16_out", "virtual_bus_out", "BlackHole 16ch Out", json!({"bus_id": "blackhole_16ch"}), 280.0, 60.0);
                add(&mut self.nodes, "bh16_in", "virtual_bus_in", "BlackHole 16ch In", json!({"bus_id": "blackhole_16ch"}), 520.0, 60.0);
                add(&mut self.nodes, "voice_comp", "compressor", "Voice Broadcast Comp", json!({"threshold_db": -16.0, "ratio": 4.0}), 760.0, 60.0);
                add(&mut self.nodes, "music_duck", "adaptive_volume", "Adaptive Music Ducker", json!({"enabled": true}), 520.0, 240.0);
                add(&mut self.nodes, "master_mix", "mixer", "FieldLog Master Mix", json!({"gain_a_db": 0.0, "gain_b_db": -4.0}), 1000.0, 140.0);
                add(&mut self.nodes, "sys_out", "system_output", "FieldLog Monitor Out", json!({"device_name": "Studio Headphones"}), 1240.0, 140.0);

                wire(&mut self.connections, "mic_in", "out", "bh16_out", "in");
                wire(&mut self.connections, "bh16_in", "out", "voice_comp", "in");
                wire(&mut self.connections, "sys_music", "out", "music_duck", "in");
                wire(&mut self.connections, "bh16_in", "out", "music_duck", "sidechain");
                wire(&mut self.connections, "voice_comp", "out", "master_mix", "in_a");
                wire(&mut self.connections, "music_duck", "out", "master_mix", "in_b");
                wire(&mut self.connections, "master_mix", "out", "sys_out", "in");

                self.context = AdaptiveContext::default();
            }
            _ => {
                // Default: "fieldlog_voice_music"
                add(&mut self.nodes, "fieldlog_mic", "mic_sensor", "FieldLog Mic + SPL", json!({}), 40.0, 60.0);
                add(&mut self.nodes, "bg_music", "app_source", "Music Apps (SCKit)", json!({"app_name": "Spotify / Apple Music"}), 40.0, 250.0);
                add(&mut self.nodes, "bh2_out", "virtual_bus_out", "BlackHole 2ch Bus Out", json!({"bus_id": "blackhole_2ch"}), 290.0, 250.0);
                add(&mut self.nodes, "bh2_in", "virtual_bus_in", "BlackHole 2ch Bus In", json!({"bus_id": "blackhole_2ch"}), 540.0, 250.0);
                add(&mut self.nodes, "voice_eq", "eq_3band", "Voice Clarity EQ", json!({"low_db": -2.0, "mid_db": 2.5, "high_db": 1.5}), 540.0, 60.0);
                add(&mut self.nodes, "adaptive_duck", "adaptive_volume", "Adaptive Volume + Duck", json!({"enabled": true, "sidechain_duck_enabled": true}), 800.0, 200.0);
                add(&mut self.nodes, "fieldlog_mix", "mixer", "FieldLog Route Mixer", json!({"gain_a_db": 0.0, "gain_b_db": -3.0}), 1060.0, 120.0);
                add(&mut self.nodes, "sys_out", "system_output", "Headphones / Monitor", json!({"device_name": "CoreAudio Output"}), 1320.0, 120.0);

                wire(&mut self.connections, "fieldlog_mic", "out", "voice_eq", "in");
                wire(&mut self.connections, "bg_music", "out", "bh2_out", "in");
                wire(&mut self.connections, "bh2_in", "out", "adaptive_duck", "in");
                wire(&mut self.connections, "voice_eq", "out", "adaptive_duck", "sidechain");
                wire(&mut self.connections, "voice_eq", "out", "fieldlog_mix", "in_a");
                wire(&mut self.connections, "adaptive_duck", "out", "fieldlog_mix", "in_b");
                wire(&mut self.connections, "fieldlog_mix", "out", "sys_out", "in");

                self.context = AdaptiveContext::default();
            }
        }
        self.evaluate_adaptive();
    }

    pub fn topo_order(&self) -> Result<Vec<String>, String> {
        let mut in_deg: HashMap<String, usize> = self
            .nodes
            .iter()
            .map(|n| (n.node_id.clone(), 0usize))
            .collect();
        let mut adj: HashMap<String, Vec<String>> = HashMap::new();
        let mut seen: HashSet<(String, String)> = HashSet::new();

        for c in &self.connections {
            let edge = (c.source_node.clone(), c.target_node.clone());
            if seen.insert(edge) {
                adj.entry(c.source_node.clone())
                    .or_default()
                    .push(c.target_node.clone());
                if let Some(d) = in_deg.get_mut(&c.target_node) {
                    *d += 1;
                }
            }
        }

        let mut q: VecDeque<String> = in_deg
            .iter()
            .filter_map(|(k, &v)| if v == 0 { Some(k.clone()) } else { None })
            .collect();
        let mut order = Vec::with_capacity(self.nodes.len());

        while let Some(cur) = q.pop_front() {
            order.push(cur.clone());
            if let Some(nexts) = adj.get(&cur) {
                for nxt in nexts {
                    if let Some(d) = in_deg.get_mut(nxt) {
                        *d -= 1;
                        if *d == 0 {
                            q.push_back(nxt.clone());
                        }
                    }
                }
            }
        }

        if order.len() != self.nodes.len() {
            return Err("Cycle detected in FieldLog audio DAG".to_string());
        }
        Ok(order)
    }

    pub fn connect(
        &mut self,
        source_node: &str,
        source_port: &str,
        target_node: &str,
        target_port: &str,
    ) -> Result<AudioConnection, String> {
        if source_node == target_node {
            return Err("Self-loop connections are not permitted".to_string());
        }
        let src = self
            .nodes
            .iter()
            .find(|n| n.node_id == source_node)
            .ok_or_else(|| format!("Source node '{source_node}' not found"))?;
        if !src.outputs.iter().any(|p| p.name == source_port) {
            return Err(format!("Output port '{source_port}' not found on '{source_node}'"));
        }
        let dst = self
            .nodes
            .iter()
            .find(|n| n.node_id == target_node)
            .ok_or_else(|| format!("Target node '{target_node}' not found"))?;
        if !dst.inputs.iter().any(|p| p.name == target_port) {
            return Err(format!("Input port '{target_port}' not found on '{target_node}'"));
        }

        let conn = AudioConnection {
            connection_id: format!("{source_node}:{source_port}->{target_node}:{target_port}"),
            source_node: source_node.to_string(),
            source_port: source_port.to_string(),
            target_node: target_node.to_string(),
            target_port: target_port.to_string(),
        };
        if self.connections.iter().any(|c| c.connection_id == conn.connection_id) {
            return Ok(conn);
        }
        self.connections.push(conn.clone());
        if let Err(err) = self.topo_order() {
            self.connections.pop();
            return Err(err);
        }
        Ok(conn)
    }

    pub fn evaluate_adaptive(&mut self) -> AdaptiveDecision {
        let ctx = &self.context;
        let spl_delta = ctx.ambient_spl_db - 45.0;
        let ambient_comp = spl_delta * if spl_delta >= 0.0 { 0.42 } else { 0.25 };
        let masking_comp = (2.2 * ctx.mid_band_noise_ratio + 1.4 * ctx.low_band_noise_ratio - 1.1)
            * ((ctx.ambient_spl_db - 40.0) / 40.0).clamp(0.0, 1.0);
        let speed_comp = if ctx.speed_kmh > 15.0 {
            (2.2 * (1.0 + (ctx.speed_kmh - 15.0) / 25.0).ln()).min(6.0)
        } else {
            0.0
        };
        let api_comp = 2.5 * ctx.weather_noise_index + 1.5 * ctx.traffic_density;
        let activity_comp = match ctx.activity.as_str() {
            "focused_work" => -2.0,
            "walking" => 1.5,
            "running" => 3.0,
            "driving" => 3.5,
            "transit" => 2.5,
            "in_call" => -4.0,
            _ => 0.0,
        };
        let meeting_comp = if ctx.calendar_in_meeting { -6.0 } else { 0.0 };

        let baseline = ambient_comp + masking_comp + speed_comp + api_comp + activity_comp + meeting_comp;
        let ml_residual = self.ml.predict(ctx);
        let mut raw_target = baseline + ml_residual;

        let nominal_spl = 65.0;
        let max_safe_spl = 85.0;
        let mut limiter_engaged = false;
        if nominal_spl + raw_target > max_safe_spl {
            raw_target = max_safe_spl - nominal_spl;
            limiter_engaged = true;
        }
        let target_gain_db = raw_target.clamp(-24.0, 18.0);

        let delta = target_gain_db - self.smoothed_gain_db;
        if delta.abs() >= 0.35 {
            let alpha = if delta > 0.0 { 0.55 } else { 0.25 };
            self.smoothed_gain_db += alpha * delta;
        }

        let desired_duck = if ctx.guidance_active {
            let base_duck = match ctx.activity.as_str() {
                "driving" => -18.0,
                "in_call" => -22.0,
                "transit" => -16.0,
                "walking" | "running" => -14.0,
                _ => -12.0,
            };
            base_duck * ctx.guidance_priority.clamp(0.35, 1.0)
        } else {
            0.0
        };
        let duck_delta = desired_duck - self.smoothed_duck_db;
        let duck_alpha = if duck_delta < 0.0 { 0.75 } else { 0.35 };
        self.smoothed_duck_db += duck_alpha * duck_delta;
        if self.smoothed_duck_db.abs() < 0.05 && desired_duck == 0.0 {
            self.smoothed_duck_db = 0.0;
        }

        let effective_gain_db = self.smoothed_gain_db + self.smoothed_duck_db;
        let est_spl = nominal_spl + effective_gain_db;
        let snr_margin = est_spl - ctx.ambient_spl_db;

        let mut reasons = Vec::new();
        if ctx.ambient_spl_db >= 70.0 {
            reasons.push(format!("high ambient noise ({:.0} dB SPL)", ctx.ambient_spl_db));
        } else if ctx.ambient_spl_db <= 36.0 {
            reasons.push(format!("quiet room ({:.0} dB SPL)", ctx.ambient_spl_db));
        }
        if ctx.speed_kmh >= 50.0 {
            reasons.push(format!("highway speed ({:.0} km/h)", ctx.speed_kmh));
        }
        if ctx.calendar_in_meeting {
            reasons.push("meeting attenuation".to_string());
        }
        if ctx.guidance_active {
            reasons.push("priority voice ducking".to_string());
        }
        if limiter_engaged {
            reasons.push("hearing-protection ceiling".to_string());
        }
        if reasons.is_empty() {
            reasons.push(format!("{} baseline", ctx.activity));
        }

        let decision = AdaptiveDecision {
            target_gain_db: (target_gain_db * 100.0).round() / 100.0,
            smoothed_gain_db: (self.smoothed_gain_db * 100.0).round() / 100.0,
            ducking_db: (self.smoothed_duck_db * 100.0).round() / 100.0,
            effective_gain_db: (effective_gain_db * 100.0).round() / 100.0,
            estimated_output_spl_db: (est_spl * 100.0).round() / 100.0,
            snr_margin_db: (snr_margin * 100.0).round() / 100.0,
            ml_residual_db: (ml_residual * 100.0).round() / 100.0,
            hearing_limiter_engaged: limiter_engaged,
            reason: reasons.join("; "),
        };
        self.last_decision = decision.clone();
        decision
    }

    /// Engage priority voice ducking on VAD barge-in and return the resulting `AdaptiveDecision`.
    /// Uses the existing adaptive ducking controller (`guidance_active` / `guidance_priority`) so
    /// output ducks smoothly rather than hard-cutting.
    pub fn apply_barge_in_duck(&mut self, speech_prob: f32) -> AdaptiveDecision {
        let priority = (speech_prob as f64).clamp(0.65, 1.0);
        self.context.guidance_active = true;
        self.context.guidance_priority = priority;
        self.evaluate_adaptive()
    }

    /// Release barge-in priority ducking when a new TTS turn begins or user stops speaking.
    pub fn clear_barge_in_duck(&mut self) -> AdaptiveDecision {
        self.context.guidance_active = false;
        self.context.guidance_priority = 0.0;
        self.evaluate_adaptive()
    }

    pub fn record_user_override(&mut self, preferred_gain_db: f64) -> Value {
        let before = self.evaluate_adaptive();
        let baseline_est = before.target_gain_db - before.ml_residual_db;
        let desired_res = (preferred_gain_db - baseline_est).clamp(-12.0, 12.0);
        let err = self.ml.update(&self.context, desired_res);
        self.smoothed_gain_db = preferred_gain_db.clamp(-24.0, 18.0);
        let after = self.evaluate_adaptive();
        json!({
            "preferred_gain_db": preferred_gain_db,
            "prediction_error_db": (err * 1000.0).round() / 1000.0,
            "new_ml_residual_db": after.ml_residual_db,
            "updates_count": self.ml.updates_count,
        })
    }

    pub fn to_json(&self) -> Value {
        json!({
            "active_preset": self.active_preset,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "execution_order": self.topo_order().unwrap_or_default(),
            "nodes": self.nodes,
            "connections": self.connections,
            "virtual_buses": self.buses,
            "adaptive": {
                "context": self.context,
                "last_decision": self.last_decision,
                "ml_model": {
                    "updates_count": self.ml.updates_count,
                    "weights": self.ml.weights,
                }
            },
            "host_devices": discover_macos_audio_devices(),
        })
    }
}

pub fn discover_macos_audio_devices() -> Vec<Value> {
    #[cfg(target_os = "macos")]
    {
        if let Ok(out) = crate::proc_supervisor::ProcessSupervisor::global()
            .command(
                crate::proc_supervisor::ProcessCategory::System,
                "macos-audio-devices",
                "system_profiler",
            )
            .args(["SPAudioDataType", "-json"])
            .output_blocking()
        {
            if out.status.success() {
                if let Ok(parsed) = serde_json::from_slice::<Value>(&out.stdout) {
                    let mut devices = Vec::new();
                    if let Some(groups) = parsed.get("SPAudioDataType").and_then(|v| v.as_array()) {
                        for group in groups {
                            if let Some(items) = group.get("_items").and_then(|v| v.as_array()) {
                                for dev in items {
                                    let name = dev.get("_name").and_then(|v| v.as_str()).unwrap_or("Audio Device");
                                    let lower = name.to_lowercase();
                                    devices.push(json!({
                                        "name": name,
                                        "sample_rate": dev.get("coreaudio_device_srate").and_then(|v| v.as_u64()).unwrap_or(48000),
                                        "input_channels": dev.get("coreaudio_device_input").and_then(|v| v.as_u64()).unwrap_or(0),
                                        "output_channels": dev.get("coreaudio_device_output").and_then(|v| v.as_u64()).unwrap_or(0),
                                        "is_virtual": lower.contains("blackhole") || lower.contains("virtual") || lower.contains("loopback"),
                                    }));
                                }
                            }
                        }
                    }
                    return devices;
                }
            }
        }
    }
    Vec::new()
}

pub fn parse_semver(ver: &str) -> (u64, u64, u64) {
    let clean = ver.trim().trim_start_matches(['v', 'V']);
    let core = clean.split('-').next().unwrap_or(clean);
    let mut parts = core.split('.').map(|p| p.parse::<u64>().unwrap_or(0));
    (
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
        parts.next().unwrap_or(0),
    )
}

pub async fn check_fieldlog_update(current_version: &str) -> Value {
    // 1. Check optional local manifest override (~/.fieldlog-update.json or ./release_manifest.json)
    for path in [
        std::path::PathBuf::from("release_manifest.json"),
        dirs_home_manifest(),
    ] {
        if path.is_file() {
            if let Ok(raw) = std::fs::read_to_string(&path) {
                if let Ok(v) = serde_json::from_str::<Value>(&raw) {
                    if let Some(latest) = v.get("version").and_then(|x| x.as_str()) {
                        let available = parse_semver(latest) > parse_semver(current_version);
                        return json!({
                            "current_version": current_version,
                            "latest_version": latest,
                            "update_available": available,
                            "release_notes": v.get("release_notes").cloned().unwrap_or_else(|| json!([])),
                            "source": "manifest",
                        });
                    }
                }
            }
        }
    }

    // 2. Check GitHub Releases (fast timeout so offline mode never blocks)
    if let Ok(client) = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(3))
        .user_agent("FieldLog-Updater")
        .build()
    {
        if let Ok(resp) = client
            .get("https://api.github.com/repos/NoJuanNobody/fieldlog-node/releases/latest")
            .send()
            .await
        {
            if resp.status().is_success() {
                if let Ok(body) = resp.json::<Value>().await {
                    if let Some(tag) = body.get("tag_name").and_then(|x| x.as_str()) {
                        let latest = tag.trim_start_matches(['v', 'V']);
                        let available = parse_semver(latest) > parse_semver(current_version);
                        let notes_str = body.get("body").and_then(|x| x.as_str()).unwrap_or("");
                        let notes: Vec<String> = notes_str
                            .lines()
                            .map(|l| l.trim().trim_start_matches(['-', '*', ' ']).to_string())
                            .filter(|l| !l.is_empty())
                            .take(6)
                            .collect();
                        return json!({
                            "current_version": current_version,
                            "latest_version": latest,
                            "update_available": available,
                            "release_notes": notes,
                            "html_url": body.get("html_url").and_then(|x| x.as_str()).unwrap_or(""),
                            "source": "github",
                        });
                    }
                }
            }
        }
    }

    // 3. Check local git upstream commits if running in dev repo
    if let Ok(out) = crate::proc_supervisor::ProcessSupervisor::global()
        .command(
            crate::proc_supervisor::ProcessCategory::Git,
            "git-upstream-commit-count",
            "git",
        )
        .args(["rev-list", "--count", "HEAD..@{u}"])
        .output()
        .await
    {
        if out.status.success() {
            if let Ok(count) = String::from_utf8_lossy(&out.stdout).trim().parse::<u64>() {
                if count > 0 {
                    let (maj, min, patch) = parse_semver(current_version);
                    let latest = format!("{maj}.{min}.{}", patch + count);
                    return json!({
                        "current_version": current_version,
                        "latest_version": latest,
                        "update_available": true,
                        "release_notes": [format!("{count} new commit(s) available on upstream branch")],
                        "source": "git",
                    });
                }
            }
        }
    }

    json!({
        "current_version": current_version,
        "latest_version": current_version,
        "update_available": false,
        "release_notes": [],
        "source": "local",
    })
}

fn dirs_home_manifest() -> std::path::PathBuf {
    let home = std::env::var("HOME").unwrap_or_else(|_| ".".to_string());
    std::path::PathBuf::from(home).join(".fieldlog-update.json")
}

/// Convert a decibel gain/attenuation value to a linear amplitude multiplier.
pub fn db_to_linear(db: f64) -> f32 {
    10.0_f64.powf(db / 20.0) as f32
}

/// Apply a smooth barge-in duck-and-fade-out ramp to a PCM16LE chunk (24kHz mono) using the
/// `AdaptiveDecision`'s `ducking_db` as the initial attenuation level and tapering smoothly to
/// zero to eliminate click/pop artifacts instead of hard-cutting the waveform.
pub fn apply_duck_fade_pcm16le(pcm: &[u8], decision: &AdaptiveDecision) -> Vec<u8> {
    let sample_count = pcm.len() / 2;
    if sample_count == 0 {
        return Vec::new();
    }
    // Cap fade tail to ~20ms (480 samples at 24kHz) so barge-in halts promptly without clicks.
    let fade_samples = sample_count.min(480);
    let duck_gain = db_to_linear(decision.ducking_db.min(-6.0));
    let mut out = Vec::with_capacity(fade_samples * 2);
    for (i, pair) in pcm.chunks_exact(2).take(fade_samples).enumerate() {
        let s = i16::from_le_bytes([pair[0], pair[1]]) as f32;
        let t = if fade_samples > 1 {
            i as f32 / (fade_samples - 1) as f32
        } else {
            1.0
        };
        // Raised-cosine taper from duck_gain down to 0.0
        let env = duck_gain * 0.5 * (1.0 + (std::f32::consts::PI * t).cos());
        let scaled = (s * env).clamp(i16::MIN as f32, i16::MAX as f32) as i16;
        out.extend_from_slice(&scaled.to_le_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dag_cycle_rejection() {
        let shared = new_shared_audio_router();
        let mut s = shared.write().unwrap();
        assert!(s.topo_order().is_ok());
        // Adding a reverse edge from sys_out -> fieldlog_mic would fail (no output on sys_out),
        // and adding fieldlog_mix -> voice_eq creates a cycle and must be rejected.
        let err = s.connect("fieldlog_mix", "out", "voice_eq", "in");
        assert!(err.is_err());
    }

    #[test]
    fn test_adaptive_ducking_and_ml_learning() {
        let shared = new_shared_audio_router();
        let mut s = shared.write().unwrap();
        s.context.ambient_spl_db = 78.0;
        s.context.speed_kmh = 100.0;
        s.context.activity = "driving".to_string();
        let base = s.evaluate_adaptive();

        s.context.guidance_active = true;
        s.context.guidance_priority = 1.0;
        for _ in 0..5 {
            s.evaluate_adaptive();
        }
        assert!(s.last_decision.ducking_db <= -14.0);

        s.context.guidance_active = false;
        let preferred = base.target_gain_db + 4.5;
        for _ in 0..8 {
            s.record_user_override(preferred);
        }
        assert!(s.ml.updates_count == 8);
        assert!(s.last_decision.ml_residual_db > 2.5);
    }

    #[test]
    fn test_semver_ordering() {
        assert!(parse_semver("0.3.0") > parse_semver("0.2.0"));
        assert!(parse_semver("v1.0.0") > parse_semver("0.9.9"));
        assert_eq!(parse_semver("0.2.0"), parse_semver("v0.2.0"));
    }

    #[test]
    fn test_barge_in_duck_and_fade_ramp() {
        let shared = new_shared_audio_router();
        let decision = {
            let mut s = shared.write().unwrap();
            s.apply_barge_in_duck(0.85)
        };
        assert!(decision.ducking_db < 0.0, "expected negative ducking_db on barge-in");

        // Constant full-scale PCM16LE tone (1000 samples)
        let mut pcm = Vec::with_capacity(2000);
        for _ in 0..1000 {
            pcm.extend_from_slice(&16000_i16.to_le_bytes());
        }
        let faded = apply_duck_fade_pcm16le(&pcm, &decision);
        assert_eq!(faded.len(), 480 * 2);
        let first = i16::from_le_bytes([faded[0], faded[1]]);
        let last = i16::from_le_bytes([faded[faded.len() - 2], faded[faded.len() - 1]]);
        assert!(first < 16000 && first > 0, "first sample should be ducked, got {first}");
        assert_eq!(last, 0, "final sample should taper smoothly to zero");

        let cleared = {
            let mut s = shared.write().unwrap();
            s.clear_barge_in_duck()
        };
        assert!(cleared.ducking_db > decision.ducking_db);
    }
}
