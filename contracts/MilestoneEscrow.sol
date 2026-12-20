// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

/// @title MilestoneEscrow — a deliberately richer validation target for the
///        heterogeneous graph builder.
///
/// Exercises in one file:
///   * an interface (IArbiter)            -> Contract node, is_interface feature
///   * an abstract base (Ownable)         -> INHERITS edge
///   * modifiers, enums, structs, mappings, events, loops
///   * constructor / receive / fallback   -> dedicated Function features
///   * internal call (_unpaidTotal)       -> CALLS_INTERNAL edge
///   * high-level external call           -> ExternalCallSite with resolved target
///   * low-level value-bearing calls      -> ExternalCallSite (low-level, sends value)
///   * one VULNERABLE release path        -> CAN_REENTER / DEFERRED_UPDATE edges
///   * one SAFE withdrawal path           -> no deferred write
interface IArbiter {
    /// @return paidOut whether the escrow was paid out by the ruling
    function ruleDispute(uint256 escrowId) external returns (bool paidOut);
}

abstract contract Ownable {
    address public owner;

    event OwnershipTransferred(address indexed previousOwner, address indexed newOwner);

    constructor() {
        owner = msg.sender;
        emit OwnershipTransferred(address(0), msg.sender);
    }

    modifier onlyOwner() {
        require(msg.sender == owner, "Ownable: caller is not the owner");
        _;
    }

    function transferOwnership(address newOwner) external onlyOwner {
        require(newOwner != address(0), "Ownable: new owner is the zero address");
        emit OwnershipTransferred(owner, newOwner);
        owner = newOwner;
    }
}

contract MilestoneEscrow is Ownable {
    enum Phase { Draft, Funded, Released, Disputed }

    struct Milestone {
        uint256 amount;
        uint64 dueDate;
        bool paid;
    }

    IArbiter public arbiter;
    uint256 public escrowId;
    Phase public phase;
    bool public locked;
    uint256 public totalFunded;
    uint256 public milestoneCount;
    mapping(uint256 => Milestone) public milestones;
    mapping(address => uint256) public claims;

    event Funded(address indexed from, uint256 amount);
    event MilestoneAdded(uint256 indexed id, uint256 amount, uint64 dueDate);
    event MilestonePaid(uint256 indexed id, address indexed to, uint256 amount);
    event Claimed(address indexed who, uint256 amount);

    modifier whenUnlocked() {
        require(!locked, "MilestoneEscrow: locked");
        _;
    }

    constructor(address _arbiter, uint256 _escrowId) {
        require(_arbiter != address(0), "zero arbiter");
        arbiter = IArbiter(_arbiter);
        escrowId = _escrowId;
        phase = Phase.Draft;
    }

    // ------------------------------------------------------------------
    // Funding: pure state effects + event, no external interaction (safe).
    // ------------------------------------------------------------------
    function fund() external payable whenUnlocked {
        require(msg.value > 0, "MilestoneEscrow: nothing sent");
        require(phase == Phase.Draft || phase == Phase.Funded, "MilestoneEscrow: wrong phase");
        totalFunded += msg.value;
        claims[msg.sender] += msg.value;
        phase = Phase.Funded;
        emit Funded(msg.sender, msg.value);
    }

    // ------------------------------------------------------------------
    // Owner schedules a milestone: struct write + counter bump.
    // ------------------------------------------------------------------
    function addMilestone(uint256 amount, uint64 dueDate) external onlyOwner {
        require(phase == Phase.Draft, "MilestoneEscrow: too late");
        require(amount > 0, "MilestoneEscrow: zero amount");
        milestones[milestoneCount] = Milestone(amount, dueDate, false);
        emit MilestoneAdded(milestoneCount, amount, dueDate);
        milestoneCount += 1;
    }

    // ------------------------------------------------------------------
    // VULNERABLE path: external calls happen BEFORE the state updates.
    //   1. this.beforeRelease() is a resolvable self-call whose reads
    //      overlap the writes below  -> CAN_REENTER / DEFERRED_UPDATE.
    //   2. worker.call{value:} is the realistic attacker vector: a malicious
    //      worker re-enters releaseMilestone during the payout while
    //      milestones[id].paid is still false and gets paid twice.
    // ------------------------------------------------------------------
    function releaseMilestone(address payable worker, uint256 id) external onlyOwner {
        require(id < milestoneCount, "MilestoneEscrow: no such milestone");
        Milestone memory m = milestones[id];
        require(!m.paid, "MilestoneEscrow: already paid");
        require(totalFunded >= m.amount, "MilestoneEscrow: underfunded");

        // external validation hook (resolved target, state overlap below)
        this.beforeRelease(id);

        // interaction first ...
        (bool ok, ) = worker.call{value: m.amount}("");
        require(ok, "MilestoneEscrow: payment failed");

        // ... effects afterwards  -> CAN_REENTER + DEFERRED_UPDATE
        milestones[id].paid = true;
        totalFunded -= m.amount;
        phase = Phase.Released;
        emit MilestonePaid(id, worker, m.amount);
    }

    /// @notice External validation hook run before the release state update.
    ///         Reads every variable that releaseMilestone writes afterwards,
    ///         which is exactly the reentrancy window the graph derives.
    function beforeRelease(uint256 id) external view {
        require(msg.sender == address(this), "MilestoneEscrow: self only");
        require(!milestones[id].paid, "MilestoneEscrow: already paid");
        require(totalFunded >= milestones[id].amount, "MilestoneEscrow: underfunded");
        require(phase != Phase.Released, "MilestoneEscrow: already released");
    }

    // ------------------------------------------------------------------
    // SAFE path: state is zeroed before the interaction (checks-effects-
    // interactions), so no deferred write exists behind this call site.
    // ------------------------------------------------------------------
    function withdrawClaim() external {
        uint256 amount = claims[msg.sender];
        require(amount > 0, "MilestoneEscrow: no claim");
        claims[msg.sender] = 0;

        (bool ok, ) = msg.sender.call{value: amount}("");
        require(ok, "MilestoneEscrow: withdraw failed");
        emit Claimed(msg.sender, amount);
    }

    // ------------------------------------------------------------------
    // Internal call + loop over state (CALLS_INTERNAL, many READS).
    // ------------------------------------------------------------------
    function _unpaidTotal() internal view returns (uint256 sum) {
        for (uint256 i = 0; i < milestoneCount; ++i) {
            if (!milestones[i].paid) {
                sum += milestones[i].amount;
            }
        }
    }

    function outstanding() external view returns (uint256) {
        return _unpaidTotal();
    }

    // ------------------------------------------------------------------
    // Dispute flow: high-level external call to another contract.
    // ------------------------------------------------------------------
    function dispute() external onlyOwner {
        require(phase == Phase.Funded, "MilestoneEscrow: not funded");
        phase = Phase.Disputed;
        locked = true;

        bool paidOut = arbiter.ruleDispute(escrowId);
        if (paidOut) {
            phase = Phase.Released;
        }
    }

    // ------------------------------------------------------------------
    // Plain value reception (receive / fallback features).
    // ------------------------------------------------------------------
    receive() external payable whenUnlocked {
        totalFunded += msg.value;
        emit Funded(msg.sender, msg.value);
    }

    fallback() external payable {
        totalFunded += msg.value;
    }
}
