-- Synced: the production of units during the game (production.py). The mod option reinforcement_learning_production
-- lists, team after team, separated by "/":
--   "<team>,<metal per second>,<energy per second>,<units to build at most, or -1>,<fire state>,<move state>
--    |<factory>,<build speed>,<unit>,<unit>...|<factory>,..."
-- Each factory of the team builds its units over and over (its own queue, on repeat); the team is given its income
-- every second; the units built get the states of the team's placed units (-1 keeps the unit's default).

if not gadgetHandler:IsSyncedCode() then
	return
end

function gadget:GetInfo()
	return {
		name    = "Reinforcement Learning Production",
		desc    = "Runs the factories of a reinforcement learning scenario",
		layer   = 1,  -- after the scenario's gadget, which places the factories
		enabled = true,
	}
end

local FRAMES_PER_SECOND = 30
-- What a team can keep in store, in seconds of its income: an income the factories cannot spend is lost beyond it.
local STORAGE_SECONDS = 30

local teams = {}         -- team -> { metal, energy, limit, fireState, moveState, queues = { factory unitDefID -> { unitDefID, ..., buildSpeed } }, built, allowed = { factory unitID -> true },
--          empty (its store is to be emptied) }
local newFactories = {}  -- factory unitID -> true: placed, their queue not given yet

local function split(text, separator)
	local parts = {}
	for part in string.gmatch(text, "([^" .. separator .. "]+)") do
		parts[#parts + 1] = part
	end
	return parts
end

local function definition(name)
	local unitDef = UnitDefNames[name]
	if not unitDef then
		error("[RL Production] unknown unit " .. tostring(name))
	end
	return unitDef.id
end

function gadget:Initialize()
	for _, entry in ipairs(split(Spring.GetModOptions().reinforcement_learning_production or "", "/")) do
		local fields = split(entry, "|")
		local values = split(fields[1], ",")
		local team = {
			metal = tonumber(values[2]), energy = tonumber(values[3]), limit = tonumber(values[4]),
			fireState = tonumber(values[5]), moveState = tonumber(values[6]),
			queues = {}, built = 0, allowed = {}, empty = true,
		}
		for index = 2, #fields do
			local names = split(fields[index], ",")
			local queue = {}
			for rank = 3, #names do
				queue[#queue + 1] = definition(names[rank])
			end
			queue.buildSpeed = tonumber(names[2])
			team.queues[definition(names[1])] = queue
		end
		teams[tonumber(values[1])] = team
	end
	if next(teams) == nil then
		gadgetHandler:RemoveGadget(self)
	end
end

-- A new episode (reinforcement_learning_scenario.lua, before it places the new factories): nothing built, nothing in
-- store. The factories of before are destroyed with their queues.
GG.ReinforcementLearningProduction = {
	reset = function()
		newFactories = {}
		for _, team in pairs(teams) do
			team.built, team.allowed, team.empty = 0, {}, true
		end
	end,
}

-- The store: empty at the start of the game, whatever the game gives, then capped.
local function setStore(teamID, team, empty)
	Spring.SetTeamResource(teamID, "ms", team.metal * STORAGE_SECONDS)
	Spring.SetTeamResource(teamID, "es", team.energy * STORAGE_SECONDS)
	if empty then
		Spring.SetTeamResource(teamID, "m", 0)
		Spring.SetTeamResource(teamID, "e", 0)
	end
end

function gadget:GameFrame(frame)
	for unitID in pairs(newFactories) do
		newFactories[unitID] = nil
		if Spring.ValidUnitID(unitID) and not Spring.GetUnitIsDead(unitID) then
			local team = teams[Spring.GetUnitTeam(unitID)]
			Spring.GiveOrderToUnit(unitID, CMD.REPEAT, { 1 }, 0)
			local factoryDefID = Spring.GetUnitDefID(unitID)
			local queue = team.queues[factoryDefID]
			Spring.SetUnitBuildSpeed(unitID, UnitDefs[factoryDefID].buildSpeed * queue.buildSpeed)
			for _, unitDefID in ipairs(queue) do
				Spring.GiveOrderToUnit(unitID, -unitDefID, {}, 0)
			end
		end
	end
	for teamID, team in pairs(teams) do
		if team.empty then
			setStore(teamID, team, true)
			team.empty = false
		end
	end
	if frame % FRAMES_PER_SECOND == 0 then
		for teamID, team in pairs(teams) do
			setStore(teamID, team, false)
			Spring.AddTeamResource(teamID, "metal", team.metal)
			Spring.AddTeamResource(teamID, "energy", team.energy)
		end
	end
end

local function isRunFactory(unitDefID, teamID)
	return teams[teamID] ~= nil and teams[teamID].queues[unitDefID] ~= nil
end

-- A unit started by one of the factories; not past the team's limit. The engine asks, then opens the factory, and only
-- then creates the unit: a factory allowed keeps its place meanwhile, or another one would take it too.
function gadget:AllowUnitCreation(unitDefID, builderID, builderTeam)
	local team = teams[builderTeam]
	if team and team.limit >= 0 and builderID and isRunFactory(Spring.GetUnitDefID(builderID), builderTeam) then
		local others = 0
		for factoryID in pairs(team.allowed) do
			if factoryID ~= builderID then
				others = others + 1
			end
		end
		local allowed = team.built + others < team.limit
		team.allowed[builderID] = allowed or nil
		return allowed
	end
	return true
end

function gadget:UnitCreated(unitID, unitDefID, teamID, builderID)
	if builderID and isRunFactory(Spring.GetUnitDefID(builderID), teamID) then
		teams[teamID].built = teams[teamID].built + 1
		teams[teamID].allowed[builderID] = nil
	end
end

function gadget:UnitDestroyed(unitID, unitDefID, teamID)
	if teams[teamID] then
		teams[teamID].allowed[unitID] = nil
	end
end

function gadget:UnitFinished(unitID, unitDefID, teamID)
	if isRunFactory(unitDefID, teamID) then
		newFactories[unitID] = true
	end
end

function gadget:UnitFromFactory(unitID, unitDefID, teamID)
	local team = teams[teamID]
	if team then
		if team.fireState >= 0 then
			Spring.GiveOrderToUnit(unitID, CMD.FIRE_STATE, { team.fireState }, 0)
		end
		if team.moveState >= 0 then
			Spring.GiveOrderToUnit(unitID, CMD.MOVE_STATE, { team.moveState }, 0)
		end
	end
end
