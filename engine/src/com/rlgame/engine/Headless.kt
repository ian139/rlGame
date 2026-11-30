package com.rlgame.engine

import com.badlogic.gdx.Gdx
import com.badlogic.gdx.backends.headless.HeadlessFiles
import com.badlogic.gdx.utils.JsonReader
import com.badlogic.gdx.utils.JsonValue
import com.badlogic.gdx.utils.JsonWriter
import com.unciv.Constants
import com.unciv.UncivGame
import com.unciv.logic.GameInfo
import com.unciv.logic.GameStarter
import com.unciv.logic.civilization.PlayerType
import com.unciv.logic.files.UncivFiles
import com.unciv.logic.map.MapSize
import com.unciv.logic.map.MapType
import com.unciv.models.metadata.BaseRuleset
import com.unciv.models.metadata.GameSettings
import com.unciv.models.metadata.GameSetupInfo
import com.unciv.models.metadata.Player
import com.unciv.models.ruleset.RulesetCache
import java.security.MessageDigest

/**
 * Headless Unciv bootstrap shared by every rlGame entry point.
 *
 * Same boot as Unciv's OjhBenchmark: libGDX files only (no application loop), one
 * process-wide UncivGame for settings, built-in rulesets only.
 */
object Headless {
    @Volatile private var booted = false

    @Synchronized
    fun boot() {
        if (booted) return
        Gdx.files = HeadlessFiles()
        val game = UncivGame(true)
        UncivGame.Current = game
        game.settings = GameSettings().apply {
            showTutorials = false
            turnsBetweenAutosaves = 1_000_000
        }
        game.files = UncivFiles(Gdx.files)
        RulesetCache.loadRulesets(noMods = true)
        booted = true
    }

    /**
     * A new all-AI game (plus the spectator Unciv requires as its one human).
     * [nations] picks the major civs; default is the first [players] in ruleset order.
     * Game setup draws on an unseeded gameId, so two calls never produce the same game;
     * reproducible runs start from a saved game instead (see [fromSave]).
     */
    fun newGame(players: Int, size: String, mapSeed: Long, nations: List<String>? = null): GameInfo {
        val ruleset = RulesetCache[BaseRuleset.Civ_V_GnK.fullName]!!
        val names = nations ?: ruleset.nations.values.filter { it.isMajorCiv }.take(players).map { it.name }
        val chosen = ArrayList(names.map { Player(it, PlayerType.AI) })
        require(chosen.size == players) { "need $players nations, got ${chosen.size}" }
        chosen.add(Player(Constants.spectator, PlayerType.Human))

        val setup = GameSetupInfo()
        setup.gameParameters.apply {
            baseRuleset = ruleset.name
            difficulty = "King"
            speed = "Quick"
            noBarbarians = true
            numberOfCityStates = 0
            shufflePlayerOrder = false
            this.players = chosen
        }
        setup.mapParameters.type = MapType.pangaea
        setup.mapParameters.mapSize = when (size) {
            "tiny" -> MapSize.Tiny
            "small" -> MapSize.Small
            "medium" -> MapSize.Medium
            else -> throw IllegalArgumentException("unknown size $size")
        }
        setup.mapParameters.seed = mapSeed
        return GameStarter.startNewGame(setup)
    }

    /** Names of the major civilizations in the base ruleset. */
    fun majorNations(): List<String> =
        RulesetCache[BaseRuleset.Civ_V_GnK.fullName]!!.nations.values.filter { it.isMajorCiv }.map { it.name }

    fun save(game: GameInfo): String = UncivFiles.gameInfoToString(game, forceZip = false)

    /** Loads [save] and re-keys its in-game RNG: every stateBasedRandom hashes the gameId. */
    fun fromSave(save: String, gameId: String): GameInfo {
        val game = UncivFiles.gameInfoFromString(save)
        game.gameId = gameId
        return game
    }

    /** Wall-clock fields that change between identical runs and carry no game state. */
    private val volatileKeys = setOf("currentTurnStartTime", "checksum", "totalTurnTimeSeconds")

    /** Serialized state with wall-clock fields removed, in Unciv's own field and element order. */
    fun stateJson(game: GameInfo): JsonValue = strip(JsonReader().parse(save(game)))

    private fun strip(v: JsonValue): JsonValue {
        var child = v.child
        while (child != null) {
            val next = child.next
            if (child.name in volatileKeys) v.remove(child.name) else strip(child)
            child = next
        }
        return v
    }

    /** Order-sensitive digest: also catches HashSet/HashMap iteration-order differences. */
    fun exactDigest(state: JsonValue): String = sha(state.toJson(JsonWriter.OutputType.minimal))

    /**
     * Order-insensitive form: object keys sorted, arrays sorted by element. Two states with the same
     * canonical form hold the same game content; they may still iterate collections in another order.
     */
    fun canonical(v: JsonValue): Any = when {
        v.isObject -> {
            val m = java.util.TreeMap<String, Any>()
            var c = v.child; while (c != null) { m[c.name] = canonical(c); c = c.next }
            m
        }
        v.isArray -> {
            val items = ArrayList<Any>()
            var c = v.child; while (c != null) { items += canonical(c); c = c.next }
            items.sortedBy { render(it) }
        }
        v.isNull -> "null"
        else -> v.toJson(JsonWriter.OutputType.minimal) ?: v.asString() ?: "null"
    }

    fun render(c: Any): String = when (c) {
        is Map<*, *> -> c.entries.joinToString(",", "{", "}") { "${it.key}:${render(it.value!!)}" }
        is List<*> -> c.joinToString(",", "[", "]") { render(it!!) }
        else -> c.toString()
    }

    fun contentDigest(canon: Any): String = sha(render(canon))

    private fun sha(s: String): String =
        MessageDigest.getInstance("SHA-256").digest(s.toByteArray()).joinToString("") { "%02x".format(it) }.take(16)

    /** Paths where two canonical states differ, depth-first, at most [limit]. */
    fun diff(a: Any?, b: Any?, path: String = "$", out: MutableList<String> = mutableListOf(), limit: Int = 12): List<String> {
        if (out.size >= limit) return out
        when {
            a is Map<*, *> && b is Map<*, *> ->
                for (k in (a.keys + b.keys).map { it.toString() }.toSortedSet()) diff(a[k], b[k], "$path.$k", out, limit)
            a is List<*> && b is List<*> ->
                if (a.size != b.size) out += "$path: ${a.size} vs ${b.size} elements"
                else for (i in a.indices) diff(a[i], b[i], "$path[$i]", out, limit)
            else -> {
                val sa = a?.let { render(it) }; val sb = b?.let { render(it) }
                if (sa != sb) out += "$path: ${sa?.take(60)} vs ${sb?.take(60)}"
            }
        }
        return out
    }

    /**
     * Decision points this turn, a proxy until an action API exists: one per unit and one per
     * city of every living major civ, plus one tech and one policy choice per civ.
     */
    fun decisionPoints(game: GameInfo): Int =
        game.getAliveMajorCivs().sumOf { it.units.getCivUnitsSize() + it.cities.size + 2 }

    fun arg(args: Array<String>, name: String, default: String): String {
        val i = args.indexOf("--$name")
        return if (i >= 0 && i + 1 < args.size) args[i + 1] else default
    }
}
