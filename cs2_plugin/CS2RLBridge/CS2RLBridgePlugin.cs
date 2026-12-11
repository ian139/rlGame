using System.Globalization;
using System.Net;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using CounterStrikeSharp.API;
using CounterStrikeSharp.API.Core;
using CounterStrikeSharp.API.Modules.Commands;
using CounterStrikeSharp.API.Modules.Entities.Constants;
using CounterStrikeSharp.API.Modules.Utils;

namespace CS2RLBridge;

public sealed class CS2RLBridgePlugin : BasePlugin
{
    public override string ModuleName => "CS2RLBridge";
    public override string ModuleVersion => "0.2.0";
    public override string ModuleAuthor => "cs2rl";
    public override string ModuleDescription =>
        "Localhost HTTP telemetry, reward events, combat scenario spawns, and fast round-reset bridge for -insecure CS2 RL.";

    private HttpListener? _listener;
    private CancellationTokenSource? _cts;
    private Task? _serverTask;

    private readonly object _lock = new();
    private StateSnapshot _latestSnapshot = new();
    private readonly List<GameEventRecord> _eventQueue = new();
    // Off by default: every bullet hit would otherwise flood the queue during training.
    private volatile bool _logImpacts;
    private readonly Dictionary<int, float> _fireDamageUntil = new();

    private int _roundIdx;
    private string _roundPhase = "warmup";
    private float _roundFreezeEndTime;
    private bool _bombPlanted;
    // 0 while the round's bomb is in play, 4 after a defuse, 5 after the explosion (reset each round).
    private int _bombEndState;
    // Plant duration (216 ticks at 64 tick, measured live 2026-12-11), for plant progress.
    private const float C4PlantSeconds = 216f / 64f;
    private float _bombPlantTime;
    private float[] _bombPos = new float[3];
    private string _bombSite = "";
    private string _roundWinner = "";
    private string _roundEndReason = "";

    private ResetRequest? _pendingScenario;
    private bool _scenarioApplied = true;
    private string _activeScenarioName = "";

    private static readonly JsonSerializerOptions JsonOptions = new()
    {
        PropertyNamingPolicy = JsonNamingPolicy.SnakeCaseLower,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    public override void Load(bool hotReload)
    {
        string procCmdline = "";
        try
        {
            if (File.Exists("/proc/self/cmdline"))
            {
                procCmdline = File.ReadAllText("/proc/self/cmdline").Replace('\0', ' ');
            }
        }
        catch
        {
            procCmdline = Environment.CommandLine;
        }
        if (Environment.GetEnvironmentVariable("CS2RL_BRIDGE_DISABLE") == "1" ||
            (!string.IsNullOrEmpty(procCmdline) &&
             !procCmdline.Contains("-dedicated", StringComparison.OrdinalIgnoreCase)))
        {
            Console.WriteLine("[CS2RLBridge] Skipping load on non-dedicated process.");
            return;
        }

        RegisterListener<Listeners.OnTick>(OnTick);
        RegisterListener<Listeners.OnMapStart>(OnMapStart);

        RegisterEventHandler<EventRoundStart>(OnRoundStart);
        RegisterEventHandler<EventRoundFreezeEnd>(OnRoundFreezeEnd);
        RegisterEventHandler<EventRoundEnd>(OnRoundEnd);
        RegisterEventHandler<EventPlayerHurt>(OnPlayerHurt);
        RegisterEventHandler<EventBulletImpact>(OnBulletImpact);
        AddCommand("cs2rl_log_impacts", "1 = queue bullet_impact events (recoil checks)",
            (player, info) => { _logImpacts = info.ArgCount > 1 && info.ArgByIndex(1) == "1"; });
        RegisterEventHandler<EventPlayerDeath>(OnPlayerDeath);
        RegisterEventHandler<EventBombPlanted>(OnBombPlanted);
        RegisterEventHandler<EventBombDefused>(OnBombDefused);
        RegisterEventHandler<EventBombExploded>(OnBombExploded);

        int port = 27099;
        var envPort = Environment.GetEnvironmentVariable("CS2RL_BRIDGE_PORT");
        if (!string.IsNullOrWhiteSpace(envPort) && int.TryParse(envPort, out var parsedPort))
        {
            port = parsedPort;
        }

        StartHttpServer(port);
        Console.WriteLine($"[CS2RLBridge] Loaded v{ModuleVersion} and listening on http://127.0.0.1:{port}/");
    }

    public override void Unload(bool hotReload)
    {
        try
        {
            _cts?.Cancel();
            _listener?.Stop();
            _listener?.Close();
        }
        catch
        {
            // Ignore shutdown errors.
        }
        base.Unload(hotReload);
    }

    private void OnMapStart(string mapName)
    {
        lock (_lock)
        {
            _roundIdx = 0;
            _roundPhase = "warmup";
            _bombPlanted = false;
            _bombEndState = 0;
            _bombSite = "";
            _bombPos = new float[3];
            _roundWinner = "";
            _roundEndReason = "";
            _eventQueue.Clear();
            _fireDamageUntil.Clear();
            _pendingScenario = null;
            _scenarioApplied = true;
            _activeScenarioName = "";
        }
    }

    private HookResult OnRoundStart(EventRoundStart ev, GameEventInfo info)
    {
        ResetRequest? pending;
        lock (_lock)
        {
            _roundIdx++;
            _roundPhase = "freezetime";
            _roundFreezeEndTime = Server.CurrentTime;
            _bombPlanted = false;
            _bombEndState = 0;
            _bombPlantTime = 0f;
            _bombPos = new float[3];
            _bombSite = "";
            _roundWinner = "";
            _roundEndReason = "";
            _fireDamageUntil.Clear();
            pending = _pendingScenario;
            _pendingScenario = null;
            _scenarioApplied = pending == null || pending.ScenarioSpawns is not { Count: > 0 };
            _activeScenarioName = pending?.ScenarioName ?? "";
            _eventQueue.Add(new GameEventRecord
            {
                Event = "round_start",
                Tick = Server.TickCount,
                RoundIdx = _roundIdx,
            });
        }

        if (pending != null && pending.ScenarioSpawns is { Count: > 0 })
        {
            var captured = pending;
            AddTimer(0.15f, () =>
            {
                ApplyScenarioOnMainThread(captured);
                lock (_lock)
                {
                    _scenarioApplied = true;
                }
            });
        }

        return HookResult.Continue;
    }

    private HookResult OnRoundFreezeEnd(EventRoundFreezeEnd ev, GameEventInfo info)
    {
        lock (_lock)
        {
            _roundPhase = "live";
            _roundFreezeEndTime = Server.CurrentTime;
            _eventQueue.Add(new GameEventRecord
            {
                Event = "round_freeze_end",
                Tick = Server.TickCount,
                RoundIdx = _roundIdx,
            });
        }
        return HookResult.Continue;
    }

    private HookResult OnRoundEnd(EventRoundEnd ev, GameEventInfo info)
    {
        string winner = ev.Winner switch
        {
            2 => "T",
            3 => "CT",
            _ => "",
        };
        string reason = ev.Reason.ToString();

        lock (_lock)
        {
            _roundPhase = "over";
            _roundWinner = winner;
            _roundEndReason = reason;
            _eventQueue.Add(new GameEventRecord
            {
                Event = "round_end",
                Tick = Server.TickCount,
                RoundIdx = _roundIdx,
                Winner = winner,
                Reason = reason,
            });
        }
        return HookResult.Continue;
    }

    private HookResult OnPlayerHurt(EventPlayerHurt ev, GameEventInfo info)
    {
        var victim = ev.Userid;
        var attacker = ev.Attacker;
        int victimSlot = (victim != null && victim.IsValid) ? victim.Slot : -1;
        int attackerSlot = (attacker != null && attacker.IsValid) ? attacker.Slot : -1;
        int victimTeam = (victim != null && victim.IsValid) ? (int)victim.TeamNum : 0;
        int attackerTeam = (attacker != null && attacker.IsValid) ? (int)attacker.TeamNum : 0;
        string weapon = ev.Weapon ?? "";

        lock (_lock)
        {
            if (victimSlot >= 0 &&
                (weapon.Contains("inferno", StringComparison.OrdinalIgnoreCase) ||
                 weapon.Contains("molotov", StringComparison.OrdinalIgnoreCase) ||
                 weapon.Contains("incgrenade", StringComparison.OrdinalIgnoreCase)))
            {
                _fireDamageUntil[victimSlot] = Server.CurrentTime + 0.30f;
            }

            _eventQueue.Add(new GameEventRecord
            {
                Event = "player_hurt",
                Tick = Server.TickCount,
                RoundIdx = _roundIdx,
                PlayerSlot = victimSlot,
                AttackerSlot = attackerSlot,
                VictimTeam = victimTeam,
                AttackerTeam = attackerTeam,
                DmgHealth = ev.DmgHealth,
                Hitgroup = ev.Hitgroup,
                Weapon = weapon,
            });
        }
        return HookResult.Continue;
    }

    private HookResult OnBulletImpact(EventBulletImpact ev, GameEventInfo info)
    {
        if (!_logImpacts)
        {
            return HookResult.Continue;
        }
        var shooter = ev.Userid;
        if (shooter == null || !shooter.IsValid)
        {
            return HookResult.Continue;
        }
        float[]? angles = null;
        float[]? eyePos = null;
        var pawn = shooter.PlayerPawn.Value;
        if (pawn != null && pawn.IsValid)
        {
            var eye = pawn.EyeAngles;
            angles = new[] { eye.X, eye.Y };
            if (pawn.AbsOrigin is Vector o)
            {
                eyePos = new[] { o.X, o.Y, o.Z + pawn.ViewOffset.Z };
            }
        }
        lock (_lock)
        {
            _eventQueue.Add(new GameEventRecord
            {
                Event = "bullet_impact",
                Tick = Server.TickCount,
                RoundIdx = _roundIdx,
                PlayerSlot = shooter.Slot,
                Pos = new[] { ev.X, ev.Y, ev.Z },
                Angles = angles,
                EyePos = eyePos,
            });
        }
        return HookResult.Continue;
    }

    private HookResult OnPlayerDeath(EventPlayerDeath ev, GameEventInfo info)
    {
        var victim = ev.Userid;
        var attacker = ev.Attacker;
        var assister = ev.Assister;

        lock (_lock)
        {
            _eventQueue.Add(new GameEventRecord
            {
                Event = "player_death",
                Tick = Server.TickCount,
                RoundIdx = _roundIdx,
                PlayerSlot = (victim != null && victim.IsValid) ? victim.Slot : -1,
                AttackerSlot = (attacker != null && attacker.IsValid) ? attacker.Slot : -1,
                AssisterSlot = (assister != null && assister.IsValid) ? assister.Slot : -1,
                VictimTeam = (victim != null && victim.IsValid) ? (int)victim.TeamNum : 0,
                AttackerTeam = (attacker != null && attacker.IsValid) ? (int)attacker.TeamNum : 0,
                AssisterTeam = (assister != null && assister.IsValid) ? (int)assister.TeamNum : 0,
                Headshot = ev.Headshot,
                Weapon = ev.Weapon ?? "",
            });
        }
        return HookResult.Continue;
    }

    private HookResult OnBombPlanted(EventBombPlanted ev, GameEventInfo info)
    {
        var planter = ev.Userid;
        int planterSlot = (planter != null && planter.IsValid) ? planter.Slot : -1;
        float[] pos = new float[3];
        if (planter != null && planter.IsValid && planter.PlayerPawn.Value?.AbsOrigin is Vector origin)
        {
            pos = new[] { origin.X, origin.Y, origin.Z };
        }
        string siteName = ResolveBombsiteLabel(ev.Site, pos);

        lock (_lock)
        {
            _bombPlanted = true;
            _bombPlantTime = Server.CurrentTime;
            _bombPos = pos;
            _bombSite = siteName;
            _eventQueue.Add(new GameEventRecord
            {
                Event = "bomb_planted",
                Tick = Server.TickCount,
                RoundIdx = _roundIdx,
                PlayerSlot = planterSlot,
                Site = siteName,
                Pos = pos,
            });
        }
        return HookResult.Continue;
    }

    private HookResult OnBombDefused(EventBombDefused ev, GameEventInfo info)
    {
        var defuser = ev.Userid;
        int defuserSlot = (defuser != null && defuser.IsValid) ? defuser.Slot : -1;
        lock (_lock)
        {
            string siteName = _bombSite;
            _bombPlanted = false;
            _bombEndState = 4;
            _bombPlantTime = 0f;
            _bombSite = "";
            _bombPos = new float[3];
            _eventQueue.Add(new GameEventRecord
            {
                Event = "bomb_defused",
                Tick = Server.TickCount,
                RoundIdx = _roundIdx,
                PlayerSlot = defuserSlot,
                Site = siteName,
            });
        }
        return HookResult.Continue;
    }

    private HookResult OnBombExploded(EventBombExploded ev, GameEventInfo info)
    {
        lock (_lock)
        {
            string siteName = _bombSite;
            _bombPlanted = false;
            _bombEndState = 5;
            _bombPlantTime = 0f;
            _bombSite = "";
            _bombPos = new float[3];
            _eventQueue.Add(new GameEventRecord
            {
                Event = "bomb_exploded",
                Tick = Server.TickCount,
                RoundIdx = _roundIdx,
                Site = siteName,
            });
        }
        return HookResult.Continue;
    }

    private static string ResolveBombsiteLabel(int siteEntityIndex, float[] plantPos)
    {
        try
        {
            var manager = Utilities.FindAllEntitiesByDesignerName<CCSPlayerResource>("cs_player_manager")
                .FirstOrDefault();
            if (manager != null && manager.IsValid)
            {
                var a = manager.BombsiteCenterA;
                var b = manager.BombsiteCenterB;
                float da = DistSq(plantPos, a);
                float db = DistSq(plantPos, b);
                return da <= db ? "A" : "B";
            }
        }
        catch
        {
            // Fallback below.
        }
        return siteEntityIndex > 0 ? "A" : "";
    }

    private static float DistSq(float[] p, Vector v)
    {
        float dx = p[0] - v.X;
        float dy = p[1] - v.Y;
        float dz = p[2] - v.Z;
        return dx * dx + dy * dy + dz * dz;
    }

    private void OnTick()
    {
        float now = Server.CurrentTime;
        int ctScore = 0;
        int tScore = 0;
        bool isWarmup = false;
        bool isFreezePeriod = false;

        try
        {
            var rulesProxy = Utilities.FindAllEntitiesByDesignerName<CCSGameRulesProxy>("cs_gamerules")
                .FirstOrDefault();
            var rules = rulesProxy?.GameRules;
            if (rules != null)
            {
                isWarmup = rules.WarmupPeriod;
                isFreezePeriod = rules.FreezePeriod;
            }

            foreach (var team in Utilities.FindAllEntitiesByDesignerName<CCSTeam>("cs_team_manager"))
            {
                if (team == null || !team.IsValid) continue;
                if (team.TeamNum == 3) ctScore = team.Score;
                else if (team.TeamNum == 2) tScore = team.Score;
            }
        }
        catch
        {
            // Ignore transient map-change entity lookups.
        }

        float[] liveBombPos = _bombPos;
        // Bomb state as the sim's bomb block codes it: 0 absent, 1 carried, 2 dropped, 3 planted,
        // 4 defused, 5 exploded. A carried bomb's position is filled from the carrier below.
        int bombState = _bombPlanted ? 3 : _bombEndState;
        float defuseProgress = 0f;
        if (_bombPlanted)
        {
            try
            {
                var c4 = Utilities.FindAllEntitiesByDesignerName<CPlantedC4>("planted_c4").FirstOrDefault();
                if (c4 != null && c4.IsValid && c4.AbsOrigin is Vector c4Pos)
                {
                    liveBombPos = new[] { c4Pos.X, c4Pos.Y, c4Pos.Z };
                }
                if (c4 != null && c4.IsValid && c4.BeingDefused && c4.DefuseLength > 0f)
                {
                    defuseProgress = Math.Clamp(1f - (c4.DefuseCountDown - now) / c4.DefuseLength, 0f, 1f);
                }
            }
            catch
            {
                // Keep cached plant coordinates.
            }
        }
        else if (bombState == 0)
        {
            try
            {
                var c4w = Utilities.FindAllEntitiesByDesignerName<CC4>("weapon_c4").FirstOrDefault(e => e != null && e.IsValid);
                if (c4w != null)
                {
                    var owner = c4w.OwnerEntity.Value;
                    if (owner != null && owner.IsValid)
                    {
                        bombState = 1;
                    }
                    else
                    {
                        bombState = 2;
                        if (c4w.AbsOrigin is Vector dropPos)
                        {
                            liveBombPos = new[] { dropPos.X, dropPos.Y, dropPos.Z };
                        }
                    }
                }
            }
            catch
            {
                // Leave the bomb absent on a transient entity read.
            }
        }

        var players = new List<PlayerSnapshot>(10);
        var controllers = Utilities.GetPlayers();
        foreach (var ctrl in controllers)
        {
            if (ctrl == null || !ctrl.IsValid || (int)ctrl.Connected != 0)
                continue;
            int teamNum = (int)ctrl.TeamNum;
            if (teamNum != 2 && teamNum != 3)
                continue;

            var snap = new PlayerSnapshot
            {
                Slot = ctrl.Slot,
                UserId = ctrl.UserId ?? -1,
                SteamId = ctrl.SteamID,
                Name = ctrl.PlayerName ?? "",
                IsBot = ctrl.IsBot,
                TeamNum = teamNum,
                PlayerAlive = ctrl.PawnIsAlive,
                Balance = ctrl.InGameMoneyServices?.Account ?? 0,
                Kills = ctrl.ActionTrackingServices?.MatchStats?.Kills ?? 0,
                TookFireDamage = _fireDamageUntil.TryGetValue(ctrl.Slot, out float until) && now <= until,
            };

            int ctrlFov = 90;
            try
            {
                if (ctrl.DesiredFOV > 0)
                {
                    ctrlFov = (int)ctrl.DesiredFOV;
                }
            }
            catch
            {
                // Keep default 90 fallback.
            }
            snap.Fov = ctrlFov;

            var pawn = ctrl.PlayerPawn.Value;
            if (pawn != null && pawn.IsValid)
            {
                snap.Health = snap.PlayerAlive ? Math.Max(0, pawn.Health) : 0;
                snap.ArmorValue = snap.PlayerAlive ? Math.Max(0, pawn.ArmorValue) : 0;

                if (pawn.AbsOrigin is Vector pos)
                {
                    snap.PosX = pos.X;
                    snap.PosY = pos.Y;
                    snap.PosZ = pos.Z;
                }
                if (pawn.AbsVelocity is Vector vel)
                {
                    snap.VelX = vel.X;
                    snap.VelY = vel.Y;
                    snap.VelZ = vel.Z;
                }

                var eye = pawn.EyeAngles;
                snap.Pitch = eye.X;
                snap.Yaw = eye.Y;
                snap.Grounded = (pawn.Flags & 1U) != 0;
                if (pawn.IsDefusing)
                {
                    snap.DefuseProgress = defuseProgress;
                }
                snap.IsScoped = pawn.IsScoped;
                snap.FlashDuration = pawn.FlashDuration;

                try
                {
                    var cam = pawn.CameraServices;
                    if (cam != null && cam.Handle != IntPtr.Zero)
                    {
                        var csCam = new CCSPlayerBase_CameraServices(cam.Handle);
                        if (csCam.FOV > 0)
                        {
                            snap.Fov = (int)csCam.FOV;
                        }
                    }
                }
                catch
                {
                    // Keep DesiredFOV / 90 fallback on transient entity state.
                }

                if (snap.PlayerAlive)
                {
                    try
                    {
                        var spottedState = pawn.EntitySpottedState;
                        if (spottedState != null)
                        {
                            snap.Spotted = spottedState.Spotted;
                            var spottedBy = new List<int>(4);
                            for (int w = 0; w < spottedState.SpottedByMask.Length; w++)
                            {
                                uint bits = spottedState.SpottedByMask[w];
                                if (bits == 0) continue;
                                for (int b = 0; b < 32; b++)
                                {
                                    if ((bits & (1u << b)) != 0)
                                    {
                                        spottedBy.Add((w << 5) + b);
                                    }
                                }
                            }
                            snap.SpottedBySlots = spottedBy;
                        }
                    }
                    catch
                    {
                        // Keep default false / empty list on transient spawn state.
                    }
                }

                if (pawn.MovementServices?.As<CCSPlayer_MovementServices>() is CCSPlayer_MovementServices mv)
                {
                    snap.DuckAmount = mv.DuckAmount;
                }

                if (pawn.ItemServices?.As<CCSPlayer_ItemServices>() is CCSPlayer_ItemServices items)
                {
                    snap.HasHelmet = items.HasHelmet;
                    snap.HasDefuser = items.HasDefuser;
                }

                var wpnServices = pawn.WeaponServices;
                if (wpnServices != null)
                {
                    var activeHandle = wpnServices.ActiveWeapon;
                    var activeWpn = activeHandle.Value;
                    if (activeWpn != null && activeWpn.IsValid)
                    {
                        int defIdx = activeWpn.AttributeManager.Item.ItemDefinitionIndex;
                        snap.ActiveWeaponId = defIdx;
                        snap.AmmoClip = Math.Max(0, activeWpn.Clip1);
                        if (activeWpn.ReserveAmmo.Length > 0)
                        {
                            snap.AmmoReserve = Math.Max(0, activeWpn.ReserveAmmo[0]);
                            snap.AmmoReservePresent = true;
                        }
                        if (activeWpn.As<CCSWeaponBase>() is CCSWeaponBase csWpn)
                        {
                            snap.IsReloading = csWpn.InReload;
                        }
                        if (defIdx == 49 && activeWpn.As<CC4>() is CC4 heldC4 && heldC4.StartedArming)
                        {
                            snap.PlantProgress = Math.Clamp(1f - (heldC4.ArmedTime - now) / C4PlantSeconds, 0f, 1f);
                        }
                        if (activeWpn.As<CCSWeaponBaseGun>() is CCSWeaponBaseGun csGun)
                        {
                            snap.ZoomLevel = csGun.ZoomLevel;
                        }
                    }

                    var inv = new List<int>(8);
                    foreach (var wHandle in wpnServices.MyWeapons)
                    {
                        var w = wHandle.Value;
                        if (w == null || !w.IsValid) continue;
                        int wid = w.AttributeManager.Item.ItemDefinitionIndex;
                        if (wid > 0)
                        {
                            inv.Add(wid);
                            if (wid == 49) snap.HasBomb = true;
                        }
                    }
                    snap.InventoryIds = inv;
                }
            }

            players.Add(snap);
        }

        players.Sort((a, b) => a.Slot.CompareTo(b.Slot));
        int carrierSlot = -1;
        if (bombState == 1)
        {
            var carrier = players.FirstOrDefault(p => p.HasBomb && p.PlayerAlive);
            if (carrier != null)
            {
                carrierSlot = carrier.Slot;
                liveBombPos = new[] { carrier.PosX, carrier.PosY, carrier.PosZ };
            }
        }

        lock (_lock)
        {
            string phase = _roundPhase;
            if (isWarmup) phase = "warmup";
            else if (isFreezePeriod && phase != "over") phase = "freezetime";
            else if (!isFreezePeriod && phase == "freezetime")
            {
                phase = "live";
                _roundPhase = "live";
                _roundFreezeEndTime = now;
            }

            float elapsed = (phase == "live" || phase == "over")
                ? Math.Max(0f, now - _roundFreezeEndTime)
                : 0f;
            float sincePlant = _bombPlanted ? Math.Max(0f, now - _bombPlantTime) : 0f;

            _latestSnapshot = new StateSnapshot
            {
                Tick = Server.TickCount,
                ServerTime = now,
                MapName = Server.MapName ?? "",
                RoundIdx = _roundIdx,
                RoundPhase = phase,
                RoundTimeElapsedSec = elapsed,
                CtScore = ctScore,
                TScore = tScore,
                BombPlanted = _bombPlanted,
                TimeSincePlantSec = sincePlant,
                BombPos = liveBombPos,
                BombSite = _bombSite,
                BombState = bombState,
                BombCarrierSlot = carrierSlot,
                RoundWinner = _roundWinner,
                RoundEndReason = _roundEndReason,
                ScenarioApplied = _scenarioApplied,
                ScenarioName = _activeScenarioName,
                Players = players,
            };
        }
    }

    private void StartHttpServer(int port)
    {
        _cts = new CancellationTokenSource();
        _listener = new HttpListener();
        _listener.Prefixes.Add($"http://127.0.0.1:{port}/");
        _listener.Start();

        _serverTask = Task.Run(async () =>
        {
            while (!_cts.IsCancellationRequested && _listener.IsListening)
            {
                HttpListenerContext? ctx = null;
                try
                {
                    ctx = await _listener.GetContextAsync();
                    await HandleRequestAsync(ctx);
                }
                catch (HttpListenerException)
                {
                    break;
                }
                catch (ObjectDisposedException)
                {
                    break;
                }
                catch (Exception ex)
                {
                    if (ctx != null)
                    {
                        try
                        {
                            await WriteJsonAsync(ctx.Response, 500, new { ok = false, error = ex.Message });
                        }
                        catch
                        {
                            // Ignore write errors on broken connections.
                        }
                    }
                }
            }
        });
    }

    private async Task HandleRequestAsync(HttpListenerContext ctx)
    {
        var req = ctx.Request;
        var path = req.Url?.AbsolutePath ?? "/";

        if (req.HttpMethod == "GET" && path == "/health")
        {
            StateSnapshot snap;
            lock (_lock) snap = _latestSnapshot;
            int humans = snap.Players.Count(p => !p.IsBot);
            await WriteJsonAsync(ctx.Response, 200, new
            {
                ok = true,
                tick = snap.Tick,
                map_name = snap.MapName,
                round_idx = snap.RoundIdx,
                round_phase = snap.RoundPhase,
                scenario_applied = snap.ScenarioApplied,
                scenario_name = snap.ScenarioName,
                num_players = snap.Players.Count,
                human_players = humans,
            });
            return;
        }

        if (req.HttpMethod == "GET" && path == "/state")
        {
            bool drain = req.QueryString["drain"] == "1" || req.QueryString["drain"] == "true";
            StateSnapshot snap;
            List<GameEventRecord> events;
            lock (_lock)
            {
                snap = _latestSnapshot;
                if (drain)
                {
                    events = new List<GameEventRecord>(_eventQueue);
                    _eventQueue.Clear();
                }
                else
                {
                    events = new List<GameEventRecord>(_eventQueue);
                }
            }
            var responseObj = new StateResponse
            {
                State = snap,
                Events = events,
            };
            await WriteJsonAsync(ctx.Response, 200, responseObj);
            return;
        }

        if (req.HttpMethod == "POST" && path == "/reset")
        {
            using var reader = new StreamReader(req.InputStream, req.ContentEncoding);
            string body = await reader.ReadToEndAsync();
            ResetRequest? resetReq = null;
            if (!string.IsNullOrWhiteSpace(body))
            {
                resetReq = JsonSerializer.Deserialize<ResetRequest>(body, JsonOptions);
            }

            var tcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            Server.NextFrame(() =>
            {
                try
                {
                    ApplyResetOnMainThread(resetReq);
                    tcs.TrySetResult(true);
                }
                catch (Exception ex)
                {
                    tcs.TrySetException(ex);
                }
            });
            await tcs.Task;
            await WriteJsonAsync(ctx.Response, 200, new { ok = true });
            return;
        }

        if (req.HttpMethod == "POST" && path == "/cmd")
        {
            using var reader = new StreamReader(req.InputStream, req.ContentEncoding);
            string body = await reader.ReadToEndAsync();
            var cmdReq = JsonSerializer.Deserialize<CmdRequest>(body, JsonOptions);
            if (cmdReq == null || string.IsNullOrWhiteSpace(cmdReq.Command))
            {
                await WriteJsonAsync(ctx.Response, 400, new { ok = false, error = "missing command" });
                return;
            }
            var tcs = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            Server.NextFrame(() =>
            {
                try
                {
                    Server.ExecuteCommand(cmdReq.Command);
                    tcs.TrySetResult(true);
                }
                catch (Exception ex)
                {
                    tcs.TrySetException(ex);
                }
            });
            await tcs.Task;
            await WriteJsonAsync(ctx.Response, 200, new { ok = true });
            return;
        }

        await WriteJsonAsync(ctx.Response, 404, new { ok = false, error = "not found" });
    }

    private void ApplyResetOnMainThread(ResetRequest? req)
    {
        if (req?.BotDifficulty is int diff)
        {
            Server.ExecuteCommand($"bot_difficulty {Math.Clamp(diff, 0, 3)}");
        }
        if (req?.Freezetime is int ft)
        {
            Server.ExecuteCommand($"mp_freezetime {Math.Clamp(ft, 0, 15)}");
        }
        if (req?.RoundTimeMin is float rt && rt > 0.05f)
        {
            string rtStr = rt.ToString("0.00", CultureInfo.InvariantCulture);
            Server.ExecuteCommand($"mp_roundtime {rtStr}; mp_roundtime_defuse {rtStr}");
        }
        if (req?.RoundRestartDelay is float rrd && rrd >= 0.0f)
        {
            string rrdStr = Math.Clamp(rrd, 0.1f, 5.0f).ToString("0.00", CultureInfo.InvariantCulture);
            Server.ExecuteCommand($"mp_round_restart_delay {rrdStr}");
        }
        if (req?.HostTimescale is float ts && ts >= 0.25f)
        {
            string tsStr = Math.Clamp(ts, 0.25f, 8.0f).ToString("0.00", CultureInfo.InvariantCulture);
            Server.ExecuteCommand($"sv_cheats 1; host_timescale {tsStr}");
        }

        if (!string.IsNullOrWhiteSpace(req?.EgoTeam))
        {
            var desired = req.EgoTeam.Trim().ToUpperInvariant() == "T" ? CsTeam.Terrorist : CsTeam.CounterTerrorist;
            foreach (var ctrl in Utilities.GetPlayers())
            {
                if (ctrl != null && ctrl.IsValid && !ctrl.IsBot && ctrl.Team != desired)
                {
                    ctrl.ChangeTeam(desired);
                }
            }
        }

        lock (_lock)
        {
            _eventQueue.Clear();
            _fireDamageUntil.Clear();
            _pendingScenario = req;
            _scenarioApplied = req == null || req.ScenarioSpawns is not { Count: > 0 };
        }

        if (!string.IsNullOrWhiteSpace(req?.Map) &&
            !string.Equals(req.Map, Server.MapName, StringComparison.OrdinalIgnoreCase))
        {
            Server.ExecuteCommand($"changelevel {req.Map}");
            return;
        }

        var rulesProxy = Utilities.FindAllEntitiesByDesignerName<CCSGameRulesProxy>("cs_gamerules")
            .FirstOrDefault();
        var rules = rulesProxy?.GameRules;
        if (rules != null && !rules.WarmupPeriod && req?.FullRestart != true)
        {
            rules.TerminateRound(0.1f, RoundEndReason.RoundDraw);
        }
        else
        {
            Server.ExecuteCommand("mp_warmup_end");
            Server.ExecuteCommand("mp_restartgame 1");
        }
    }

    private static void ApplyScenarioOnMainThread(ResetRequest req)
    {
        var spawns = req.ScenarioSpawns;
        if (spawns == null || spawns.Count == 0) return;

        var allPlayers = Utilities.GetPlayers()
            .Where(p => p != null && p.IsValid && (p.TeamNum == 2 || p.TeamNum == 3))
            .ToList();

        var ctSpawns = spawns.Where(s => string.Equals(s.Team, "CT", StringComparison.OrdinalIgnoreCase)).ToList();
        var tSpawns = spawns.Where(s => string.Equals(s.Team, "T", StringComparison.OrdinalIgnoreCase)).ToList();
        var untypedSpawns = spawns.Where(s => string.IsNullOrWhiteSpace(s.Team)).ToList();

        if (ctSpawns.Count > 0 || tSpawns.Count > 0)
        {
            var ctPlayers = allPlayers
                .Where(p => p.TeamNum == 3)
                .OrderBy(p => p.IsBot ? 1 : 0)
                .ThenBy(p => p.Slot)
                .ToList();
            var tPlayers = allPlayers
                .Where(p => p.TeamNum == 2)
                .OrderBy(p => p.IsBot ? 1 : 0)
                .ThenBy(p => p.Slot)
                .ToList();

            ApplyTeamSpawns(ctPlayers, ctSpawns, req.SlayUnusedBots == true);
            ApplyTeamSpawns(tPlayers, tSpawns, req.SlayUnusedBots == true);
        }
        else if (untypedSpawns.Count > 0)
        {
            var ordered = allPlayers
                .OrderBy(p => p.IsBot ? 1 : 0)
                .ThenBy(p => p.Slot)
                .ToList();
            ApplyTeamSpawns(ordered, untypedSpawns, req.SlayUnusedBots == true);
        }
    }

    private static void ApplyTeamSpawns(
        List<CCSPlayerController> players,
        List<ScenarioSpawn> spawns,
        bool slayUnused)
    {
        for (int i = 0; i < players.Count; i++)
        {
            var ctrl = players[i];
            if (i >= spawns.Count)
            {
                if (slayUnused && ctrl.IsBot && ctrl.PawnIsAlive)
                {
                    ctrl.CommitSuicide(false, true);
                }
                continue;
            }

            var sp = spawns[i];
            var pawn = ctrl.PlayerPawn.Value;
            if (pawn == null || !pawn.IsValid) continue;

            if (sp.Pos is { Length: 3 })
            {
                var pos = new Vector(sp.Pos[0], sp.Pos[1], sp.Pos[2]);
                var ang = new QAngle(sp.Pitch ?? 0f, sp.Yaw ?? 0f, 0f);
                pawn.Teleport(pos, ang, new Vector(0f, 0f, 0f));
            }
            if (sp.Health is int hp && hp > 0)
            {
                pawn.Health = hp;
            }
            if (!string.IsNullOrWhiteSpace(sp.Weapon))
            {
                ctrl.RemoveWeapons();
                ctrl.GiveNamedItem("weapon_knife");
                ctrl.GiveNamedItem(ctrl.TeamNum == 2 ? "weapon_glock" : "weapon_usp_silencer");
                if (sp.HasBomb == true && ctrl.TeamNum == 2)
                {
                    ctrl.GiveNamedItem("weapon_c4");
                }
                ctrl.GiveNamedItem(sp.Weapon);
            }
            else if (sp.HasBomb == true && ctrl.TeamNum == 2)
            {
                ctrl.GiveNamedItem("weapon_c4");
            }
        }
    }

    private static async Task WriteJsonAsync(HttpListenerResponse resp, int statusCode, object payload)
    {
        var bytes = JsonSerializer.SerializeToUtf8Bytes(payload, JsonOptions);
        resp.StatusCode = statusCode;
        resp.ContentType = "application/json";
        resp.ContentLength64 = bytes.Length;
        await resp.OutputStream.WriteAsync(bytes);
        resp.OutputStream.Close();
    }

    public sealed class StateResponse
    {
        public StateSnapshot State { get; set; } = new();
        public List<GameEventRecord> Events { get; set; } = new();
    }

    public sealed class StateSnapshot
    {
        public int Tick { get; set; }
        public float ServerTime { get; set; }
        public string MapName { get; set; } = "";
        public int RoundIdx { get; set; }
        public string RoundPhase { get; set; } = "warmup";
        public float RoundTimeElapsedSec { get; set; }
        public int CtScore { get; set; }
        public int TScore { get; set; }
        public bool BombPlanted { get; set; }
        public float TimeSincePlantSec { get; set; }
        public float[] BombPos { get; set; } = new float[3];
        public int BombState { get; set; }
        public int BombCarrierSlot { get; set; } = -1;
        public string BombSite { get; set; } = "";
        public string RoundWinner { get; set; } = "";
        public string RoundEndReason { get; set; } = "";
        public bool ScenarioApplied { get; set; } = true;
        public string ScenarioName { get; set; } = "";
        public List<PlayerSnapshot> Players { get; set; } = new();
    }

    public sealed class PlayerSnapshot
    {
        public int Slot { get; set; }
        public int UserId { get; set; }
        public ulong SteamId { get; set; }
        public string Name { get; set; } = "";
        public bool IsBot { get; set; }
        public int TeamNum { get; set; }
        public bool PlayerAlive { get; set; }
        public int Health { get; set; }
        public int ArmorValue { get; set; }
        public bool HasHelmet { get; set; }
        public bool HasDefuser { get; set; }
        public bool HasBomb { get; set; }
        public int Balance { get; set; }
        public int Kills { get; set; }
        public float Pitch { get; set; }
        public float Yaw { get; set; }
        public float PosX { get; set; }
        public float PosY { get; set; }
        public float PosZ { get; set; }
        public float VelX { get; set; }
        public float VelY { get; set; }
        public float VelZ { get; set; }
        public bool Grounded { get; set; }
        public float DuckAmount { get; set; }
        public bool IsScoped { get; set; }
        public int ZoomLevel { get; set; }
        public bool IsReloading { get; set; }
        public int AmmoClip { get; set; }
        public int AmmoReserve { get; set; }
        public bool AmmoReservePresent { get; set; }
        public float FlashDuration { get; set; }
        public bool TookFireDamage { get; set; }
        public int ActiveWeaponId { get; set; }
        // 0-1 while this player plants (C4 in hand, arming) or defuses; 0 otherwise.
        public float PlantProgress { get; set; }
        public float DefuseProgress { get; set; }
        public List<int> InventoryIds { get; set; } = new();
        public bool Spotted { get; set; }
        public List<int> SpottedBySlots { get; set; } = new();
        public int Fov { get; set; } = 90;
    }

    public sealed class GameEventRecord
    {
        public string Event { get; set; } = "";
        public int Tick { get; set; }
        public int RoundIdx { get; set; }
        public int? PlayerSlot { get; set; }
        public int? AttackerSlot { get; set; }
        public int? AssisterSlot { get; set; }
        public int? VictimTeam { get; set; }
        public int? AttackerTeam { get; set; }
        public int? AssisterTeam { get; set; }
        public int? DmgHealth { get; set; }
        public int? Hitgroup { get; set; }
        public bool? Headshot { get; set; }
        public string? Weapon { get; set; }
        public string? Site { get; set; }
        public float[]? Pos { get; set; }
        // bullet_impact: shooter's [eye pitch, eye yaw] and eye position when the event fires.
        public float[]? Angles { get; set; }
        public float[]? EyePos { get; set; }
        public string? Winner { get; set; }
        public string? Reason { get; set; }
    }

    public sealed class ResetRequest
    {
        public string? Map { get; set; }
        public string? EgoTeam { get; set; }
        public int? BotDifficulty { get; set; }
        public int? Freezetime { get; set; }
        public float? RoundTimeMin { get; set; }
        public float? RoundRestartDelay { get; set; }
        public float? HostTimescale { get; set; }
        public bool? FullRestart { get; set; }
        public bool? SlayUnusedBots { get; set; }
        public string? ScenarioName { get; set; }
        public List<ScenarioSpawn>? ScenarioSpawns { get; set; }
    }

    public sealed class ScenarioSpawn
    {
        public string? Team { get; set; }
        public float[]? Pos { get; set; }
        public float? Pitch { get; set; }
        public float? Yaw { get; set; }
        public string? Weapon { get; set; }
        public int? Health { get; set; }
        public bool? HasBomb { get; set; }
    }

    public sealed class CmdRequest
    {
        public string Command { get; set; } = "";
    }
}
