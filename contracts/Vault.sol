// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

contract ReentrantVault {
    mapping(address => uint256) public balances;

    function deposit() external payable {
        balances[msg.sender] += msg.value;
    }

    // Vulnerable: external call BEFORE state update.
    // Slither resolves `this.onWithdraw(...)` to ReentrantVault.onWithdraw.
    // onWithdraw reads/writes `balances`, and this function writes
    // `balances[msg.sender]` after the call -> overlap -> CAN_REENTER edge.
    function vulnerableWithdraw() external {
        uint256 bal = balances[msg.sender];
        require(bal > 0, "zero balance");
        this.onWithdraw(msg.sender, bal);   // external call
        balances[msg.sender] = 0;           // deferred update
        payable(msg.sender).transfer(bal);
    }

    function onWithdraw(address user, uint256 amount) external {
        // Re-entry surface: reads and writes the same state variable.
        // A malicious hook could re-enter vulnerableWithdraw here.
        if (balances[user] >= amount) {
            balances[user] = 0;
        }
    }

    // Safe: state update BEFORE external interaction -> no deferred write -> no edge.
    function safeWithdraw() external {
        uint256 bal = balances[msg.sender];
        require(bal > 0, "zero balance");
        balances[msg.sender] = 0;           // update first
        payable(msg.sender).transfer(bal);  // then interact
    }
}