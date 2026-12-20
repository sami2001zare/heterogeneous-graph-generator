// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

// Safe counterpart to Vault.sol (ReentrantVault).
//
// Follows checks-effects-interactions: every state update happens BEFORE
// any external interaction. The graph builder therefore finds no state
// write reachable after an external call site, so it must NOT emit
// CAN_REENTER or DEFERRED_UPDATE edges for this contract (graph_label=0).
contract SafeVault {
    mapping(address => uint256) public balances;

    function deposit() external payable {
        balances[msg.sender] += msg.value;
    }

    // Safe: state is zeroed BEFORE the external transfer — a re-entering
    // callback observes balances[msg.sender] == 0 and cannot withdraw twice.
    function safeWithdraw() external {
        uint256 bal = balances[msg.sender];
        require(bal > 0, "zero balance");
        balances[msg.sender] = 0;           // effects first
        payable(msg.sender).transfer(bal);  // interaction afterwards
    }

    // Read-only helper: no state writes after any call.
    function balanceOf(address user) external view returns (uint256) {
        return balances[user];
    }
}
